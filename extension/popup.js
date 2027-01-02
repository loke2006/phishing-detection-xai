/*
 * Popup rendering for the registrable-domain detector.
 *
 * The backend returns one object per page:
 *   { url, title, url_features, html_features, domain_features, ssl_features, prediction }
 * and prediction carries the verdict, the per-model votes, the feature vector the models were
 * actually served, and the SHAP explanation of the decision.
 *
 * Everything shown here is read from that response. Nothing is recomputed in the popup, so what
 * the user sees is what the models saw.
 */

document.addEventListener("DOMContentLoaded", () => {

    const el = (id) => document.getElementById(id);

    const siteElement = el("site");
    const statusElement = el("backend-status");
    const verdictBox = el("verdict-box");
    const verdictElement = el("verdict");
    const verdictMeta = el("verdict-meta");
    const summaryElement = el("explanation-summary");
    const evidenceElement = el("evidence");
    const gridElement = el("feature-grid");
    const modelsElement = el("models");
    const certElement = el("cert");
    const evidenceNote = el("evidence-note");

    // Feature groups, in the order the model is served them.
    const GROUPS = [
        ["URL", ["https_enabled"]],
        ["Page", ["has_external_form_submit", "iframe_count"]],
        ["Domain registration", ["domain_age_days", "days_to_expiry", "rdap_available"]],
        ["DNS", ["dns_a_count", "dns_has_mx", "dns_status_ok", "dns_status_nodata",
                 "dns_status_nxdomain", "dns_status_servfail", "dns_status_error"]],
        ["Domain spelling", ["reg_digit_count", "reg_hyphen_count", "reg_tld_cheap",
                             "reg_punycode"]],
        ["Missing", ["domain_age_missing"]]
    ];

    const LABELS = {
        https_enabled: "HTTPS",
        has_external_form_submit: "Form posts elsewhere",
        iframe_count: "Iframes",
        domain_age_days: "Domain age (days)",
        days_to_expiry: "Expires in (days)",
        rdap_available: "Registration found",
        dns_a_count: "A records",
        dns_has_mx: "Receives mail",
        dns_status_ok: "DNS ok",
        dns_status_nodata: "No address",
        dns_status_nxdomain: "Does not exist",
        dns_status_servfail: "Zone broken",
        dns_status_error: "Lookup failed",
        reg_digit_count: "Digits in domain",
        reg_hyphen_count: "Hyphens in domain",
        reg_tld_cheap: "Low-cost TLD",
        reg_punycode: "Non-ASCII domain",
        domain_age_missing: "Age unknown"
    };

    const BINARY = new Set([
        "https_enabled", "has_external_form_submit", "rdap_available",
        "dns_has_mx", "dns_status_ok", "dns_status_nodata", "dns_status_nxdomain",
        "dns_status_servfail", "dns_status_error", "reg_tld_cheap", "reg_punycode",
        "domain_age_missing"
    ]);

    let attempts = 0;
    const startedAt = Date.now();

    // A cold analysis on an uncached domain runs RDAP, DNS and a page fetch, and the
    // first one on a slow machine can take well over the 30 seconds the old counter
    // allowed. Poll until the background has a result, and show the elapsed time so a
    // slow lookup does not look like a stuck popup.
    const GIVE_UP_AFTER_MS = 180000;

    function text(node, value) {
        node.textContent = value == null ? "" : String(value);
    }

    function value(feature, raw) {
        if (raw === null || raw === undefined || Number.isNaN(raw)) return "unknown";
        const n = Number(raw);
        if (!Number.isFinite(n)) return "unknown";
        if (BINARY.has(feature)) return n >= 0.5 ? "yes" : "no";
        if (Number.isInteger(n)) return n.toLocaleString();
        return n.toFixed(2);
    }

    function renderFeatures(prediction, domainFeatures) {
        const served = prediction.features_used || {};
        gridElement.innerHTML = "";

        for (const [group, features] of GROUPS) {
            const title = document.createElement("div");
            title.className = "group-title";
            title.textContent = group;
            gridElement.appendChild(title);

            for (const feature of features) {
                const row = document.createElement("div");
                row.className = "kv";

                const key = document.createElement("span");
                key.textContent = LABELS[feature] || feature;

                const val = document.createElement("span");
                const shown = value(feature, served[feature]);
                val.textContent = shown;
                if (shown === "unknown") val.className = "unknown";

                row.appendChild(key);
                row.appendChild(val);
                gridElement.appendChild(row);
            }
        }
    }

    // Rows that describe the registrable domain. When the host has none, the DNS
    // answers in the explanation are about a name that does not exist to look up,
    // so they are left out of the human-facing list and stay in the feature grid.
    const DOMAIN_EVIDENCE = new Set([
        "domain_age_days", "days_to_expiry", "rdap_available", "domain_age_missing",
        "dns_a_count", "dns_has_mx", "dns_status_ok", "dns_status_nodata",
        "dns_status_nxdomain", "dns_status_servfail", "dns_status_error"
    ]);

    function renderEvidence(explanation, domainApplicable) {
        evidenceElement.innerHTML = "";
        if (!explanation || !explanation.available) {
            summaryElement.textContent = "No explanation was returned for this page.";
            return;
        }

        text(summaryElement, explanation.summary || "");

        // Two features are kept out of the human-facing evidence list and stay in the
        // feature grid: missing-value indicators ("the age was found" is the absence of a
        // flag), and rdap_available, whose local contribution is positive for only 2.7% of
        // rows and is an interaction the reader cannot reason about. Everything else is
        // a line a person can nod at.
        const SUPPRESSED = new Set(["rdap_available"]);
        const rows = (explanation.towards_verdict || []).slice(0, 3)
            .concat((explanation.against_verdict || []).slice(0, 2))
            .filter((row) => {
                const feature = String(row.feature || "");
                if (feature.endsWith("_missing") || SUPPRESSED.has(feature)) return false;
                if (domainApplicable === false && DOMAIN_EVIDENCE.has(feature)) return false;
                return true;
            });

        const groups = [
            ["Pushing towards phishing", rows.filter((r) => Number(r.points || 0) > 0), "up"],
            ["Pushing towards legitimate", rows.filter((r) => Number(r.points || 0) < 0), "down"]
        ];

        for (const [title, items, direction] of groups) {
            if (!items.length) continue;

            const heading = document.createElement("li");
            heading.className = "evidence-heading";
            heading.textContent = title;
            evidenceElement.appendChild(heading);

            for (const row of items) {
                const li = document.createElement("li");

                const fact = document.createElement("span");
                fact.textContent = row.fact || row.label || row.feature;

                const points = document.createElement("span");
                const p = Number(row.points || 0);
                points.className = "points " + direction;
                points.textContent = (p >= 0 ? "+" : "\u2212") + Math.abs(p).toFixed(1) + " pts";

                li.appendChild(fact);
                li.appendChild(points);
                evidenceElement.appendChild(li);
            }
        }
    }

    function renderModels(prediction) {
        modelsElement.innerHTML = "";
        const models = prediction.models || [];
        for (const model of models) {
            const chip = document.createElement("span");
            chip.className = "chip " + (model.prediction === "PHISHING" ? "phishing" : "legitimate");
            const pct = Math.round((model.phishing_probability || 0) * 100);
            chip.innerHTML = "";
            const name = document.createElement("b");
            name.textContent = model.model;
            chip.appendChild(name);
            chip.appendChild(document.createTextNode(" " + pct + "%"));
            modelsElement.appendChild(chip);
        }

        const legend = document.createElement("div");
        legend.className = "models-legend";
        legend.textContent = "Each chip is that model's probability of phishing; 50% is the decision line.";
        modelsElement.appendChild(legend);
    }

    function renderVerdict(prediction) {
        const verdict = prediction.verdict || "UNCERTAIN";
        const abstained = prediction.abstained ||
            verdict === "INSUFFICIENT_EVIDENCE";

        verdictBox.className = "verdict " +
            (abstained ? "abstain" : verdict === "PHISHING" ? "phishing" : "legitimate");

        text(verdictElement, abstained ? "NOT ENOUGH EVIDENCE" :
            verdict === "PHISHING" ? "PHISHING" : "LEGITIMATE");

        if (abstained) {
            text(verdictMeta, prediction.abstain_reason ||
                "The domain lookups did not return enough to decide.");
        } else {
            const votes = `${prediction.phishing_votes} of ${prediction.total_models} models`;
            const pct = Math.round((prediction.phishing_probability || 0) * 100);
            text(verdictMeta,
                `${votes} call this phishing; mean phishing probability ${pct}%`);
        }
    }

    function humanIssuer(raw) {
        if (!raw) return null;
        const parts = {};
        for (const piece of String(raw).split(",")) {
            const [k, v] = piece.split("=").map((x) => (x || "").trim());
            if (k && v) parts[k] = v;
        }
        const org = parts.organizationName || parts.commonName || null;
        const country = parts.countryName || null;
        if (!org) return null;
        return country ? `${org}, ${country}` : org;
    }

    function humanDate(iso) {
        if (!iso) return null;
        const d = new Date(iso);
        if (Number.isNaN(d.getTime())) return String(iso).slice(0, 10);
        return d.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
    }

    function renderCertificate(ssl) {
        if (!ssl || !ssl.https_enabled) {
            certElement.textContent = "Certificate: the page is not served over HTTPS.";
            return;
        }
        const status = ssl.certificate_check_status || "unavailable";
        const issuer = humanIssuer(ssl.certificate_issuer);
        const expiry = humanDate(ssl.certificate_expiry_date);

        const bits = [];
        if (issuer) bits.push(issuer);
        if (expiry) bits.push("expires " + expiry);
        const detail = bits.length ? bits.join(", ") : "no certificate details";

        certElement.textContent =
            `Certificate (shown, not scored \u2014 the model does not use it): `
            + `${status}${status === "verified" ? ", " : " \u2014 "}${detail}.`;
    }

    function displayData(response) {
        if (!response || !response.analysis) {
            return false;
        }

        const analysis = response.analysis;
        const pageData = response.data || {};

        if (analysis.status === "error") {
            text(statusElement, "Backend unavailable");
            text(verdictElement, "NO RESULT");
            verdictBox.className = "verdict abstain";
            text(verdictMeta, analysis.message || "The backend did not answer.");
            return true;
        }

        const prediction = analysis.prediction || {};
        if (!prediction.available) {
            text(statusElement, "Model unavailable");
            text(verdictElement, "NO RESULT");
            verdictBox.className = "verdict abstain";
            text(verdictMeta, prediction.error || "The model files did not load.");
            return true;
        }

        text(siteElement, analysis.url || pageData.url || "");
        text(statusElement, "Backend connected");

        renderVerdict(prediction);
        // Say which evidence was missing whenever a verdict is reported without it,
        // so the caveat is visible next to the verdict rather than buried in the grid.
        text(evidenceNote, prediction.evidence_missing || "");
        renderEvidence(prediction.decision_explanation, prediction.domain_evidence_applicable);
        renderFeatures(prediction, analysis.domain_features);
        renderModels(prediction);
        renderCertificate(analysis.ssl_features);

        return true;
    }

    let activeTabId = null;

    function requestPageData() {
        attempts++;
        const elapsed = Date.now() - startedAt;
        if (elapsed > GIVE_UP_AFTER_MS) {
            text(statusElement, "No result yet");
            text(verdictElement, "NO RESULT");
            text(verdictMeta, "The analysis is still running in the background. "
                + "Reopen this popup in a moment to see the result.");
            return;
        }

        chrome.runtime.sendMessage({ type: "GET_PAGE_DATA", tabId: activeTabId }, (response) => {
            if (chrome.runtime.lastError) {
                text(statusElement, "Extension error");
                return;
            }
            const done = displayData(response);
            if (!done) {
                const secs = Math.round((Date.now() - startedAt) / 1000);
                text(statusElement, secs >= 3 ? `Analyzing... ${secs}s` : "Analyzing...");
                setTimeout(requestPageData, 500);
            }
        });
    }

    const params = new URLSearchParams(location.search);
    const requestedTabId = params.get("tabId");
    if (requestedTabId) {
        activeTabId = Number(requestedTabId);
        requestPageData();
        return;
    }

    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        activeTabId = tabs && tabs[0] ? tabs[0].id : null;
        requestPageData();
    });

});
