const configuredApiUrl = (process.env.REACT_APP_API_URL || "").trim();
const isLocalBrowser =
  typeof window !== "undefined"
  && ["localhost", "127.0.0.1"].includes(window.location.hostname);

// Production must use the same-origin Vercel function, which invokes SageMaker.
// REACT_APP_API_URL is only for direct local FastAPI development.
export const API_URL = isLocalBrowser ? configuredApiUrl : "";

const SESSION_STORAGE_KEY = "repo_qa_session_id";
const LAST_REPO_URL_KEY = "repo_qa_last_repo_url";

function generateHighEntropySessionId() {
  if (typeof window !== "undefined" && window.crypto?.getRandomValues) {
    const bytes = new Uint8Array(32);
    window.crypto.getRandomValues(bytes);
    let binary = "";
    for (let i = 0; i < bytes.length; i += 1) {
      binary += String.fromCharCode(bytes[i]);
    }
    return window
      .btoa(binary)
      .replace(/\+/g, "-")
      .replace(/\//g, "_")
      .replace(/=+$/g, "");
  }
  return window.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function getSessionId() {
  let value = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
  if (!value || value.length < 16) {
    value = generateHighEntropySessionId();
    window.sessionStorage.setItem(SESSION_STORAGE_KEY, value);
  }
  return value;
}

export function resetSessionId() {
  window.sessionStorage.removeItem(SESSION_STORAGE_KEY);
  return getSessionId();
}

export function getLastRepoUrl() {
  return window.sessionStorage.getItem(LAST_REPO_URL_KEY) || "";
}

export function setLastRepoUrl(url) {
  if (url) {
    window.sessionStorage.setItem(LAST_REPO_URL_KEY, String(url));
  } else {
    window.sessionStorage.removeItem(LAST_REPO_URL_KEY);
  }
}

export function getSessionHeaders(sessionId = getSessionId()) {
  return {
    "X-Session-Id": sessionId,
  };
}
