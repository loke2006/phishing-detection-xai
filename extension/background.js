const BACKEND_URL = "http://127.0.0.1:8000/analyze";


// Extension installed
chrome.runtime.onInstalled.addListener(() => {
    console.log("AI Phishing Detection extension installed.");
});


// Results are stored per tab in session storage so they survive the
// MV3 service worker being suspended, and the popup always shows the
// result for the tab the user is looking at.
function tabKey(tabId) {
    return `tab_${tabId}`;
}

async function saveTabState(tabId, state) {
    await chrome.storage.session.set({ [tabKey(tabId)]: state });
}

async function getTabState(tabId) {
    const stored = await chrome.storage.session.get(tabKey(tabId));
    return stored[tabKey(tabId)] || null;
}


function updateBadge(tabId, prediction) {

    if (!prediction || !prediction.available) {
        chrome.action.setBadgeText({ tabId, text: "" });
        return;
    }

    if (prediction.verdict === "PHISHING") {
        chrome.action.setBadgeText({ tabId, text: "!" });
        chrome.action.setBadgeBackgroundColor({ tabId, color: "#d93025" });
    } else if (prediction.verdict === "LEGITIMATE") {
        chrome.action.setBadgeText({ tabId, text: "OK" });
        chrome.action.setBadgeBackgroundColor({ tabId, color: "#188038" });
    } else if (prediction.verdict === "INSUFFICIENT_EVIDENCE" || prediction.abstained) {
        // Both domain lookups failed: say so rather than guess either way.
        chrome.action.setBadgeText({ tabId, text: "~" });
        chrome.action.setBadgeBackgroundColor({ tabId, color: "#f9ab00" });
    } else {
        chrome.action.setBadgeText({ tabId, text: "?" });
        chrome.action.setBadgeBackgroundColor({ tabId, color: "#f9ab00" });
    }
}


async function analyzePage(tabId, pageData) {

    await saveTabState(tabId, { data: pageData, analysis: null });

    let analysis;

    try {
        const response = await fetch(BACKEND_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(pageData)
        });

        if (!response.ok) {
            throw new Error(`Backend returned HTTP ${response.status}`);
        }

        analysis = await response.json();
        console.log("Backend response:", analysis);

    } catch (error) {
        console.error("Backend connection error:", error);
        analysis = {
            status: "error",
            message: "Backend connection failed"
        };
    }

    // Ignore stale results if the tab navigated to another page meanwhile.
    const current = await getTabState(tabId);
    if (current && current.data && current.data.url !== pageData.url) {
        return;
    }

    await saveTabState(tabId, { data: pageData, analysis });
    updateBadge(tabId, analysis.prediction);
}


chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {

    // Page data from content script
    if (message.type === "PAGE_DATA") {

        const tabId = sender.tab && sender.tab.id;

        // Only analyse top-level pages from a real tab
        if (tabId === undefined || sender.frameId !== 0) {
            return false;
        }

        analyzePage(tabId, message.data);
        return false;
    }

    // Popup requests data for a specific tab
    if (message.type === "GET_PAGE_DATA") {

        getTabState(message.tabId).then(state => {
            sendResponse(state || { data: null, analysis: null });
        });

        return true; // async response
    }

    return false;
});


// Clean up when a tab is closed
chrome.tabs.onRemoved.addListener(tabId => {
    chrome.storage.session.remove(tabKey(tabId));
});
