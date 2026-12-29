document.addEventListener("DOMContentLoaded", () => {

    // ==========================================
    // BASIC PAGE INFORMATION
    // ==========================================

    const websiteElement = document.getElementById("website");
    const titleElement = document.getElementById("title");


    // ==========================================
    // URL FEATURES
    // ==========================================

    const urlLengthElement = document.getElementById("url-length");
    const dotCountElement = document.getElementById("dot-count");
    const digitCountElement = document.getElementById("digit-count");
    const keywordCountElement = document.getElementById("keyword-count");
    const keywordsElement = document.getElementById("keywords");


    // ==========================================
    // HTML FEATURES
    // ==========================================

    const formCountElement = document.getElementById("form-count");
    const hiddenInputCountElement = document.getElementById("hidden-input-count");
    const externalScriptCountElement = document.getElementById("external-script-count");
    const iframeCountElement = document.getElementById("iframe-count");


    // ==========================================
    // DOMAIN FEATURES
    // ==========================================

    const domainNameElement = document.getElementById("domain-name");
    const resolvedIpElement = document.getElementById("resolved-ip");
    const domainAgeElement = document.getElementById("domain-age");
    const registrationDateElement = document.getElementById("registration-date");
    const expirationDateElement = document.getElementById("expiration-date");
    const rdapAvailableElement = document.getElementById("rdap-available");


    // ==========================================
    // SSL FEATURES
    // ==========================================

    const httpsEnabledElement = document.getElementById("https-enabled");
    const certificateValidElement = document.getElementById("certificate-valid");
    const certificateExpiryElement = document.getElementById("certificate-expiry");
    const certificateIssuerElement = document.getElementById("certificate-issuer");


    // ==========================================
    // BACKEND STATUS / VERDICT
    // ==========================================

    const backendStatusElement = document.getElementById("backend-status");
    const verdictBoxElement = document.getElementById("verdict-box");
    const verdictElement = document.getElementById("verdict");
    const verdictDetailElement = document.getElementById("verdict-detail");

    const explanationSummaryElement = document.getElementById("explanation-summary");
    const explanationNoteElement = document.getElementById("explanation-note");
    const explanationGroupsElement = document.getElementById("explanation-groups");
    const modelResultsElement = document.getElementById("model-results");


    // ==========================================
    // EXPLANATION RENDERING
    // ==========================================

    function formatPoints(points) {
        const sign = points > 0 ? "+" : "\u2212";
        return `${sign}${Math.abs(points).toFixed(1)} pts`;
    }

    function agreementText(item) {
        const agreeing = item.models_agreeing;
        const total = item.models_explained;

        if (!total) {
            return "";
        }
        if (agreeing === total) {
            return `all ${total} models that voted this way agree`;
        }
        return `${agreeing} of ${total} models that voted this way agree`;
    }

    function factorElement(item, maxPoints) {

        const row = document.createElement("li");
        row.className = `factor ${item.direction}`;

        const text = document.createElement("div");
        text.className = "factor-text";
        text.textContent = item.fact;

        const meta = document.createElement("div");
        meta.className = "factor-meta";

        const chip = document.createElement("span");
        chip.className = `chip ${item.direction}`;
        chip.textContent = formatPoints(item.points);

        meta.append(chip);

        const agreement = agreementText(item);
        if (agreement) {
            const note = document.createElement("span");
            note.className = "agreement";
            note.textContent = agreement;
            meta.append(note);
        }

        const track = document.createElement("div");
        track.className = "bar-track";

        const bar = document.createElement("div");
        bar.className = `bar ${item.direction}`;
        const width = maxPoints > 0
            ? Math.max((Math.abs(item.points) / maxPoints) * 100, 3)
            : 0;
        bar.style.width = `${width}%`;

        track.append(bar);
        row.append(text, meta, track);

        return row;
    }

    function factorGroup(title, items, maxPoints) {

        const wrapper = document.createElement("div");
        wrapper.className = "factor-group";

        const heading = document.createElement("h4");
        heading.textContent = title;
        wrapper.append(heading);

        if (!items || items.length === 0) {
            const empty = document.createElement("p");
            empty.className = "empty";
            empty.textContent = "Nothing in the model pushed this way.";
            wrapper.append(empty);
            return wrapper;
        }

        const list = document.createElement("ul");
        list.className = "factor-list";
        items.forEach(item => list.append(factorElement(item, maxPoints)));
        wrapper.append(list);

        return wrapper;
    }

    function displayDecisionExplanation(prediction) {

        explanationGroupsElement.replaceChildren();
        explanationSummaryElement.textContent = "";
        explanationNoteElement.textContent = "";

        const decision = prediction && prediction.decision_explanation;

        if (!decision || !decision.available) {

            explanationSummaryElement.textContent =
                "No explanation for this verdict.";

            if (decision && decision.error) {
                explanationNoteElement.textContent = decision.error;
            } else if (prediction && prediction.explanation &&
                       prediction.explanation.error) {
                explanationNoteElement.textContent =
                    prediction.explanation.error;
            }
            return;
        }

        explanationSummaryElement.textContent = decision.summary || "";

        const towardsPhishing = decision.pushes_towards_phishing || [];
        const towardsLegitimate = decision.pushes_towards_legitimate || [];

        const all = towardsPhishing.concat(towardsLegitimate);
        const maxPoints = Math.max(...all.map(item => Math.abs(item.points)), 1);

        const phishingGroup = factorGroup(
            "Pushed towards phishing", towardsPhishing, maxPoints);
        const legitimateGroup = factorGroup(
            "Pushed towards legitimate", towardsLegitimate, maxPoints);

        // Show the side that decided the verdict first.
        if (decision.verdict_direction === "legitimate") {
            explanationGroupsElement.append(legitimateGroup, phishingGroup);
        } else {
            explanationGroupsElement.append(phishingGroup, legitimateGroup);
        }

        const methods = (decision.based_on_models || [])
            .map(name => {
                const model = (prediction.models || [])
                    .find(entry => entry.model === name);
                return model && model.explanation
                    ? `${name} (${model.explanation.method})`
                    : name;
            });

        let note =
            "Contributions are in probability points for the phishing class, " +
            "measured against a page whose features are all at their training " +
            "medians. ";

        if (methods.length) {
            note += `Explained models: ${methods.join(", ")}.`;
        }

        if (decision.negligible_features && decision.negligible_features.length) {
            note += " Moved the prediction by less than a point: " +
                decision.negligible_features
                    .map(name => name.replace(/_/g, " "))
                    .join(", ") + ".";
        }

        if (decision.unused_features && decision.unused_features.length) {
            note += " Features with no effect on this page: " +
                decision.unused_features
                    .map(name => name.replace(/_/g, " "))
                    .join(", ") + ".";
        }

        explanationNoteElement.textContent = note;
    }


    function modelCard(model) {

        const card = document.createElement("div");
        card.className = "model-card";

        const head = document.createElement("div");
        head.className = "model-head";

        const name = document.createElement("span");
        name.className = "model-name";
        name.textContent = model.model;

        const result = document.createElement("span");
        result.className =
            `model-verdict ${model.prediction === "PHISHING" ? "phishing" : "legitimate"}`;
        result.textContent =
            `${model.prediction} ${(model.phishing_probability * 100).toFixed(1)}% phishing`;

        head.append(name, result);
        card.append(head);

        const explanation = model.explanation;

        if (!explanation || !explanation.available) {

            const unavailable = document.createElement("p");
            unavailable.className = "model-why";
            unavailable.textContent =
                "No SHAP explanation for this model: " +
                ((explanation && explanation.error) || "not available");
            card.append(unavailable);
            return card;
        }

        const why = document.createElement("p");
        why.className = "model-why";

        const top = (explanation.top_features || []).slice(0, 3);
        why.textContent = top.length
            ? top.map(item => `${item.fact} (${formatPoints(item.points)})`).join("; ")
            : "No feature moved this model away from its baseline.";

        card.append(why);

        const details = document.createElement("details");

        const summary = document.createElement("summary");
        summary.textContent =
            `All 16 features, ${explanation.method}`;
        details.append(summary);

        const list = document.createElement("ul");
        list.className = "factor-list compact";

        (explanation.all_features || []).forEach(item => {
            const entry = document.createElement("li");
            entry.className = `factor ${item.direction}`;

            const text = document.createElement("div");
            text.className = "factor-text";
            text.textContent = item.fact;

            const meta = document.createElement("div");
            meta.className = "factor-meta";

            const chip = document.createElement("span");
            chip.className = `chip ${item.direction}`;
            chip.textContent = formatPoints(item.points);

            meta.append(chip);
            entry.append(text, meta);
            list.append(entry);
        });

        details.append(list);
        card.append(details);

        return card;
    }


    function displayPrediction(prediction) {

        verdictBoxElement.className = "";
        modelResultsElement.replaceChildren();

        displayDecisionExplanation(prediction);

        if (!prediction || !prediction.available) {

            verdictElement.textContent = "Model unavailable";
            verdictDetailElement.textContent =
                (prediction && prediction.error) ||
                "No prediction returned by backend";
            return;
        }

        if (prediction.verdict === "PHISHING") {
            verdictBoxElement.className = "phishing";
            verdictElement.textContent = "PHISHING";
        } else if (prediction.verdict === "LEGITIMATE") {
            verdictBoxElement.className = "legitimate";
            verdictElement.textContent = "LEGITIMATE";
        } else {
            verdictElement.textContent = "UNCERTAIN";
        }

        verdictDetailElement.textContent =
            `${prediction.phishing_votes}/${prediction.total_models} models flag phishing · ` +
            `avg phishing probability ${(prediction.phishing_probability * 100).toFixed(1)}%`;

        prediction.models.forEach(model => {
            modelResultsElement.append(modelCard(model));
        });
    }


    // ==========================================
    // DISPLAY DATA
    // ==========================================

    function displayData(response) {

        if (!response || !response.data) {
            return false;
        }

        const data = response.data;

        websiteElement.textContent = data.url;
        titleElement.textContent = data.title;

        if (data.url_features) {

            const urlFeatures = data.url_features;

            urlLengthElement.textContent = urlFeatures.url_length;
            dotCountElement.textContent = urlFeatures.dot_count;
            digitCountElement.textContent = urlFeatures.digit_count;
            keywordCountElement.textContent = urlFeatures.suspicious_keyword_count;

            if (urlFeatures.suspicious_keywords &&
                urlFeatures.suspicious_keywords.length > 0) {
                keywordsElement.textContent =
                    urlFeatures.suspicious_keywords.join(", ");
            } else {
                keywordsElement.textContent = "None";
            }
        }

        if (data.html_features) {

            const htmlFeatures = data.html_features;

            formCountElement.textContent = htmlFeatures.form_count;
            hiddenInputCountElement.textContent = htmlFeatures.hidden_input_count;
            externalScriptCountElement.textContent = htmlFeatures.external_script_count;
            iframeCountElement.textContent = htmlFeatures.iframe_count;
        }

        if (response.analysis) {

            const analysis = response.analysis;

            if (analysis.status === "success") {

                backendStatusElement.textContent = "Connected to the backend";
                displayPrediction(analysis.prediction);

            } else {

                backendStatusElement.textContent =
                    "Backend error: " + (analysis.message || "Backend responded with an error");

                verdictElement.textContent = "No verdict";
                verdictDetailElement.textContent =
                    "Is the backend running on 127.0.0.1:8000?";

                // Nothing more to wait for
                return true;
            }

            if (analysis.domain_features) {

                const domainFeatures = analysis.domain_features;

                domainNameElement.textContent =
                    domainFeatures.domain_name || "Unavailable";
                resolvedIpElement.textContent =
                    domainFeatures.resolved_ip || "Unavailable";

                if (domainFeatures.domain_age_days !== null &&
                    domainFeatures.domain_age_days !== undefined) {
                    domainAgeElement.textContent =
                        `${domainFeatures.domain_age_days} days`;
                } else {
                    domainAgeElement.textContent = "Unavailable";
                }

                registrationDateElement.textContent =
                    domainFeatures.registration_date || "Unavailable";
                expirationDateElement.textContent =
                    domainFeatures.expiration_date || "Unavailable";
                rdapAvailableElement.textContent =
                    domainFeatures.registration_data_available ? "Yes" : "No";
            }

            if (analysis.ssl_features) {

                const sslFeatures = analysis.ssl_features;

                httpsEnabledElement.textContent =
                    sslFeatures.https_enabled ? "Yes" : "No";
                certificateValidElement.textContent =
                    sslFeatures.certificate_valid ? "Yes" : "No";
                certificateExpiryElement.textContent =
                    sslFeatures.certificate_expiry_date || "Unavailable";
                certificateIssuerElement.textContent =
                    sslFeatures.certificate_issuer || "Unavailable";

                // SSL data successfully received
                return true;
            }
        }

        return false;
    }


    // ==========================================
    // REQUEST DATA FROM BACKGROUND
    // ==========================================

    // Normally the popup analyses the tab it is open on. Opening
    // popup.html?tabId=<id> shows the result for a specific tab, which is
    // what the end-to-end test uses because a popup loaded in a tab is
    // itself the active tab.
    const params = new URLSearchParams(window.location.search);
    const requestedTabId = params.get("tabId");

    let activeTabId = null;
    let attempts = 0;

    function requestPageData() {

        attempts++;

        // Stop polling after ~30 s
        if (attempts > 60) {
            backendStatusElement.textContent =
                "No data for this page (try reloading it)";
            verdictElement.textContent = "No verdict";
            return;
        }

        chrome.runtime.sendMessage(
            { type: "GET_PAGE_DATA", tabId: activeTabId },

            (response) => {

                if (chrome.runtime.lastError) {
                    console.error(chrome.runtime.lastError);
                    backendStatusElement.textContent =
                        "Extension communication error";
                    return;
                }

                const sslDataAvailable = displayData(response);

                // If SSL analysis is not available yet, try again shortly.
                if (!sslDataAvailable) {
                    backendStatusElement.textContent = "Analyzing website...";
                    setTimeout(requestPageData, 500);
                }
            }
        );
    }

    if (requestedTabId) {
        activeTabId = Number(requestedTabId);
        requestPageData();
        return;
    }

    chrome.tabs.query(
        { active: true, currentWindow: true },
        (tabs) => {
            activeTabId = tabs && tabs[0] ? tabs[0].id : null;
            requestPageData();
        }
    );

});
