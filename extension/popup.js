document.addEventListener("DOMContentLoaded", () => {

    // ==========================================
    // BASIC PAGE INFORMATION
    // ==========================================

    const websiteElement =
        document.getElementById("website");

    const titleElement =
        document.getElementById("title");


    // ==========================================
    // URL FEATURES
    // ==========================================

    const urlLengthElement =
        document.getElementById("url-length");

    const dotCountElement =
        document.getElementById("dot-count");

    const digitCountElement =
        document.getElementById("digit-count");

    const keywordCountElement =
        document.getElementById("keyword-count");

    const keywordsElement =
        document.getElementById("keywords");


    // ==========================================
    // HTML FEATURES
    // ==========================================

    const formCountElement =
        document.getElementById("form-count");

    const hiddenInputCountElement =
        document.getElementById("hidden-input-count");

    const externalScriptCountElement =
        document.getElementById("external-script-count");

    const iframeCountElement =
        document.getElementById("iframe-count");


    // ==========================================
    // DOMAIN FEATURES
    // ==========================================

    const domainNameElement =
        document.getElementById("domain-name");

    const resolvedIpElement =
        document.getElementById("resolved-ip");

    const domainAgeElement =
        document.getElementById("domain-age");

    const registrationDateElement =
        document.getElementById("registration-date");

    const expirationDateElement =
        document.getElementById("expiration-date");

    const rdapAvailableElement =
        document.getElementById("rdap-available");


    // ==========================================
    // SSL FEATURES
    // ==========================================

    const httpsEnabledElement =
        document.getElementById("https-enabled");

    const certificateValidElement =
        document.getElementById("certificate-valid");

    const certificateExpiryElement =
        document.getElementById("certificate-expiry");

    const certificateIssuerElement =
        document.getElementById("certificate-issuer");


    // ==========================================
    // BACKEND STATUS
    // ==========================================

    const backendStatusElement =
        document.getElementById("backend-status");


    // ==========================================
    // MODEL VERDICT
    // ==========================================

    const verdictBoxElement =
        document.getElementById("verdict-box");

    const verdictElement =
        document.getElementById("verdict");

    const verdictDetailElement =
        document.getElementById("verdict-detail");

    const modelResultsElement =
        document.getElementById("model-results");


    const explanationNoteElement =
        document.getElementById("explanation-note");

    const explanationListElement =
        document.getElementById("explanation-list");


    function displayExplanation(explanation) {

        explanationListElement.replaceChildren();

        if (!explanation || !explanation.available) {
            explanationNoteElement.textContent =
                "Explanation unavailable" +
                (explanation && explanation.error ? `: ${explanation.error}` : "");
            return;
        }

        explanationNoteElement.textContent =
            `Top factors behind the ${explanation.model} prediction ` +
            `(${(explanation.predicted_phishing_probability * 100).toFixed(1)}% phishing). ` +
            "Red pushes towards phishing, green towards legitimate.";

        const maxImpact = Math.max(
            ...explanation.top_features.map(f => Math.abs(f.shap_value)),
            1e-9
        );

        explanation.top_features.forEach(item => {

            const reason = document.createElement("div");
            reason.className = "reason";

            const head = document.createElement("div");
            head.className = "reason-head";

            const label = document.createElement("span");
            label.textContent = item.label;

            const value = document.createElement("span");
            value.className = "reason-value";

            const direction = document.createElement("span");
            direction.className = `reason-direction ${item.direction}`;
            direction.textContent =
                (item.shap_value > 0 ? " ▲ " : " ▼ ") +
                `${(Math.abs(item.shap_value) * 100).toFixed(1)}%`;

            value.append(`${item.value}`, direction);
            head.append(label, value);

            const track = document.createElement("div");
            track.className = "reason-bar-track";

            const bar = document.createElement("div");
            bar.className = `reason-bar ${item.direction}`;
            bar.style.width =
                `${(Math.abs(item.shap_value) / maxImpact) * 100}%`;

            track.appendChild(bar);
            reason.append(head, track);
            explanationListElement.appendChild(reason);
        });
    }


    function displayPrediction(prediction) {

        verdictBoxElement.className = "";
        modelResultsElement.replaceChildren();

        displayExplanation(prediction && prediction.explanation);

        if (!prediction || !prediction.available) {

            verdictElement.textContent = "⚠️ Model unavailable";

            verdictDetailElement.textContent =
                (prediction && prediction.error) ||
                "No prediction returned by backend";

            return;
        }

        if (prediction.verdict === "PHISHING") {
            verdictBoxElement.className = "phishing";
            verdictElement.textContent = "🚨 PHISHING";
        } else if (prediction.verdict === "LEGITIMATE") {
            verdictBoxElement.className = "legitimate";
            verdictElement.textContent = "✅ LEGITIMATE";
        } else {
            verdictElement.textContent = "⚠️ UNCERTAIN";
        }

        verdictDetailElement.textContent =
            `${prediction.phishing_votes}/${prediction.total_models} models flag phishing · ` +
            `avg phishing probability ${(prediction.phishing_probability * 100).toFixed(1)}%`;

        prediction.models.forEach(result => {

            const row = document.createElement("tr");

            const nameCell = document.createElement("td");
            nameCell.textContent = result.model;

            const resultCell = document.createElement("td");
            resultCell.textContent =
                `${result.prediction} (${result.confidence}%)`;

            row.append(nameCell, resultCell);
            modelResultsElement.appendChild(row);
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


        // ==========================================
        // BASIC PAGE INFORMATION
        // ==========================================

        websiteElement.textContent =
            data.url;

        titleElement.textContent =
            data.title;


        // ==========================================
        // URL FEATURES
        // ==========================================

        if (data.url_features) {

            const urlFeatures =
                data.url_features;


            urlLengthElement.textContent =
                urlFeatures.url_length;

            dotCountElement.textContent =
                urlFeatures.dot_count;

            digitCountElement.textContent =
                urlFeatures.digit_count;

            keywordCountElement.textContent =
                urlFeatures.suspicious_keyword_count;


            if (
                urlFeatures.suspicious_keywords &&
                urlFeatures.suspicious_keywords.length > 0
            ) {

                keywordsElement.textContent =
                    urlFeatures.suspicious_keywords.join(", ");

            } else {

                keywordsElement.textContent =
                    "None";
            }
        }


        // ==========================================
        // HTML FEATURES
        // ==========================================

        if (data.html_features) {

            const htmlFeatures =
                data.html_features;


            formCountElement.textContent =
                htmlFeatures.form_count;

            hiddenInputCountElement.textContent =
                htmlFeatures.hidden_input_count;

            externalScriptCountElement.textContent =
                htmlFeatures.external_script_count;

            iframeCountElement.textContent =
                htmlFeatures.iframe_count;
        }


        // ==========================================
        // BACKEND ANALYSIS
        // ==========================================

        if (response.analysis) {

            const analysis =
                response.analysis;


            if (analysis.status === "success") {

                backendStatusElement.textContent =
                    "🟢 Backend connected successfully";

                displayPrediction(analysis.prediction);

            } else {

                backendStatusElement.textContent =
                    "⚠️ " + (analysis.message || "Backend responded with an error");

                verdictElement.textContent = "⚠️ No verdict";
                verdictDetailElement.textContent =
                    "Is the backend running on 127.0.0.1:8000?";

                // Nothing more to wait for
                return true;
            }


            // ==========================================
            // DOMAIN FEATURES
            // ==========================================

            if (analysis.domain_features) {

                const domainFeatures =
                    analysis.domain_features;


                domainNameElement.textContent =
                    domainFeatures.domain_name ||
                    "Unavailable";


                resolvedIpElement.textContent =
                    domainFeatures.resolved_ip ||
                    "Unavailable";


                if (
                    domainFeatures.domain_age_days !== null &&
                    domainFeatures.domain_age_days !== undefined
                ) {

                    domainAgeElement.textContent =
                        domainFeatures.domain_age_days +
                        " days";

                } else {

                    domainAgeElement.textContent =
                        "Unavailable";
                }


                registrationDateElement.textContent =
                    domainFeatures.registration_date ||
                    "Unavailable";


                expirationDateElement.textContent =
                    domainFeatures.expiration_date ||
                    "Unavailable";


                rdapAvailableElement.textContent =
                    domainFeatures.registration_data_available
                        ? "Yes"
                        : "No";
            }


            // ==========================================
            // SSL FEATURES
            // ==========================================

            if (analysis.ssl_features) {

                const sslFeatures =
                    analysis.ssl_features;


                httpsEnabledElement.textContent =
                    sslFeatures.https_enabled
                        ? "Yes"
                        : "No";


                certificateValidElement.textContent =
                    sslFeatures.certificate_valid
                        ? "Yes"
                        : "No";


                certificateExpiryElement.textContent =
                    sslFeatures.certificate_expiry_date ||
                    "Unavailable";


                certificateIssuerElement.textContent =
                    sslFeatures.certificate_issuer ||
                    "Unavailable";


                // SSL data successfully received
                return true;
            }
        }

        return false;
    }


    // ==========================================
    // REQUEST DATA FROM BACKGROUND
    // ==========================================

    let activeTabId = null;
    let attempts = 0;

    function requestPageData() {

        attempts++;

        // Stop polling after ~30 s
        if (attempts > 60) {
            backendStatusElement.textContent =
                "⚠️ No data for this page (try reloading it)";
            verdictElement.textContent = "⚠️ No verdict";
            return;
        }

        chrome.runtime.sendMessage(
            {
                type: "GET_PAGE_DATA",
                tabId: activeTabId
            },

            (response) => {

                if (chrome.runtime.lastError) {

                    console.error(
                        chrome.runtime.lastError
                    );

                    backendStatusElement.textContent =
                        "❌ Extension communication error";

                    return;
                }


                const sslDataAvailable =
                    displayData(response);


                // If SSL analysis is not available yet,
                // try again shortly.
                if (!sslDataAvailable) {

                    backendStatusElement.textContent =
                        "⏳ Analyzing website...";

                    setTimeout(
                        requestPageData,
                        500
                    );
                }
            }
        );
    }


    // Start requesting data for the active tab
    chrome.tabs.query(
        { active: true, currentWindow: true },
        (tabs) => {
            activeTabId = tabs && tabs[0] ? tabs[0].id : null;
            requestPageData();
        }
    );

});