console.log("AI Phishing Detection: content script loaded.");


function extractURLFeatures(url) {

    let parsedURL;

    try {
        parsedURL = new URL(url);
    } catch (error) {
        console.error("Invalid URL:", error);
        return null;
    }

    const urlLength = url.length;

    const dotCount = (url.match(/\./g) || []).length;

    const digitCount = (url.match(/[0-9]/g) || []).length;


    const suspiciousKeywords = [
        "login",
        "signin",
        "verify",
        "verification",
        "secure",
        "account",
        "update",
        "confirm",
        "password",
        "banking",
        "payment",
        "wallet",
        "authentication"
    ];


    const lowerURL = url.toLowerCase();

    const detectedKeywords = suspiciousKeywords.filter(keyword =>
        lowerURL.includes(keyword)
    );


    return {
        url_length: urlLength,
        dot_count: dotCount,
        digit_count: digitCount,
        suspicious_keyword_count: detectedKeywords.length,
        suspicious_keywords: detectedKeywords
    };
}


/*
 * Extract HTML / DOM features
 */
function extractHTMLFeatures() {

    // Number of <form> elements
    const formCount =
        document.querySelectorAll("form").length;


    // Number of hidden input fields
    const hiddenInputCount =
        document.querySelectorAll(
            'input[type="hidden"]'
        ).length;


    // Number of <script> elements
    const scripts =
        document.querySelectorAll("script");


    // Count external scripts
    let externalScriptCount = 0;

    scripts.forEach(script => {

        const src = script.getAttribute("src");

        if (src && src.trim() !== "") {
            externalScriptCount++;
        }

    });


    // Number of iframes
    const iframeCount =
        document.querySelectorAll("iframe").length;


    // Does any form submit to a different host? (model feature)
    let hasExternalFormSubmit = 0;

    document.querySelectorAll("form[action]").forEach(form => {

        const action = form.getAttribute("action");

        if (!action || !action.trim()) {
            return;
        }

        try {
            const actionURL = new URL(action, window.location.href);

            if (
                (actionURL.protocol === "http:" || actionURL.protocol === "https:") &&
                actionURL.hostname.toLowerCase() !==
                    window.location.hostname.toLowerCase()
            ) {
                hasExternalFormSubmit = 1;
            }
        } catch (error) {
            // Ignore malformed form actions
        }
    });


    return {

        // Display values
        form_count: formCount,

        hidden_input_count: hiddenInputCount,

        external_script_count: externalScriptCount,

        iframe_count: iframeCount,

        // Model features (same definitions as training)
        has_external_form_submit: hasExternalFormSubmit,

        hidden_input_signal: hiddenInputCount > 0 ? 1 : 0,

        javascript_count: scripts.length
    };
}


/*
 * Current webpage
 */

const url = window.location.href;


const pageData = {

    url: url,

    title: document.title,

    url_features: extractURLFeatures(url),

    html_features: extractHTMLFeatures()
};


/*
 * Display information in console
 */

console.log("Current page:", pageData);


/*
 * Send data to background service worker
 */

chrome.runtime.sendMessage({

    type: "PAGE_DATA",

    data: pageData

});