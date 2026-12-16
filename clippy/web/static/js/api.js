const CSRF = { "X-Clippy-Request": "1" };
const JSON_HEADERS = { "Content-Type": "application/json", ...CSRF };

function failure(status, statusText, body) {
  const detail = body?.detail;
  const err = new Error(typeof detail === "string" ? detail : detail?.message || statusText || "Request failed");
  if (detail?.key) err.t = { key: detail.key, params: detail.params || {} };
  err.status = status;
  return err;
}

async function request(path, options = {}) {
  const res = await fetch(path, { ...options, headers: JSON_HEADERS });
  if (!res.ok) {
    let body = null;
    try { body = await res.json(); } catch { body = null; }
    throw failure(res.status, res.statusText, body);
  }
  return res.json();
}

function upload(chatId, file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", `/api/chats/${chatId}/assets?name=${encodeURIComponent(file.name)}`);
    xhr.setRequestHeader("X-Clippy-Request", "1");
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress?.(e.loaded / e.total); };
    xhr.onload = () => {
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch { body = null; }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(failure(xhr.status, xhr.statusText, body));
    };
    xhr.onerror = () => reject(failure(0, "Network error", null));
    xhr.send(file);
  });
}

export const api = {
  status: () => request("/api/status"),
  i18n: () => request("/api/i18n"),
  chats: () => request("/api/chats"),
  chat: (id) => request(`/api/chats/${id}`),
  createChat: () => request("/api/chats", { method: "POST" }),
  renameChat: (id, title) => request(`/api/chats/${id}`, { method: "PATCH", body: JSON.stringify({ title }) }),
  deleteChat: (id) => request(`/api/chats/${id}`, { method: "DELETE" }),
  chatStorage: (id) => request(`/api/chats/${id}/storage`),
  storage: () => request("/api/storage"),
  storageGc: (protectGolden = true) => request(`/api/storage/gc?protect_golden=${protectGolden ? "true" : "false"}`, { method: "POST" }),
  glossary: () => request("/api/glossary"),
  saveGlossary: (terms) => request("/api/glossary", { method: "PUT", body: JSON.stringify({ terms }) }),
  send: (id, text, attachments = []) =>
    request(`/api/chats/${id}/messages`, { method: "POST", body: JSON.stringify({ text, attachments }) }),
  upload,
  undo: (id, number) => request(`/api/chats/${id}/clips/${number}/undo`, { method: "POST" }),
  settings: () => request("/api/settings"),
  saveProfileLinks: (profileLinks) =>
    request("/api/settings", { method: "PUT", body: JSON.stringify({ profile_links: profileLinks }) }),
  savePostSlots: (postSlots) =>
    request("/api/settings", { method: "PUT", body: JSON.stringify({ post_slots: postSlots }) }),
  llm: () => request("/api/llm"),
  llmModels: (mode) => request(`/api/llm/models?mode=${encodeURIComponent(mode)}`),
  saveLlm: (body) => request("/api/llm", { method: "PUT", body: JSON.stringify(body) }),
  llmProblem: (body) => request("/api/llm/problem", { method: "POST", body: JSON.stringify(body) }),
  testLlm: (body) => request("/api/llm/test", { method: "POST", body: JSON.stringify(body) }),
  llmChains: () => request("/api/llm/chains"),
  saveLlmChains: (body) => request("/api/llm/chains", { method: "PUT", body: JSON.stringify(body) }),
  resetLlmHealth: () => request("/api/llm/health/reset", { method: "POST" }),
  testLlmChain: (role) => request("/api/llm/chains/test", { method: "POST", body: JSON.stringify({ role }) }),
  campaigns: () => request("/api/campaigns"),
  addCampaign: (body) => request("/api/campaigns", { method: "POST", body: JSON.stringify(body) }),
  saveCampaign: (id, body) => request(`/api/campaigns/${id}`, { method: "PUT", body: JSON.stringify(body) }),
  deleteCampaign: (id) => request(`/api/campaigns/${id}`, { method: "DELETE" }),
  clipCampaign: (id) => request(`/api/campaigns/${id}/clip`, { method: "POST" }),
  refreshCampaign: (id) => request(`/api/campaigns/${id}/refresh`, { method: "POST" }),
  addCampaignPost: (id, clipper, url) =>
    request(`/api/campaigns/${id}/posts`, { method: "POST", body: JSON.stringify({ clipper, url }) }),
  removeCampaignPost: (id, post) => request(`/api/campaigns/${id}/posts/${post}`, { method: "DELETE" }),
  accounts: () => request("/api/accounts"),
  connectAccount: (platform) => request(`/api/accounts/${platform}/connect`, { method: "POST" }),
  disconnectAccount: (platform) => request(`/api/accounts/${platform}`, { method: "DELETE" }),
  setupAccount: (platform, values) => request(`/api/accounts/${platform}/app`, { method: "PUT", body: JSON.stringify({ values }) }),
  forgetAccountApp: (platform) => request(`/api/accounts/${platform}/app`, { method: "DELETE" }),
  instagramToken: (token) => request("/api/accounts/instagram", { method: "PUT", body: JSON.stringify({ token }) }),
  publish: (id, number, body) =>
    request(`/api/chats/${id}/clips/${number}/publish`, { method: "POST", body: JSON.stringify(body) }),
  linkPost: (id, number, url) =>
    request(`/api/chats/${id}/clips/${number}/posts`, { method: "POST", body: JSON.stringify({ url }) }),
  unlinkPost: (id, number, postId) =>
    request(`/api/chats/${id}/clips/${number}/posts/${postId}`, { method: "DELETE" }),
  updatePostStats: (id, number, postId, body) =>
    request(`/api/chats/${id}/clips/${number}/posts/${postId}/stats`, { method: "PATCH", body: JSON.stringify(body) }),
  clipAppearance: (id, number) => request(`/api/chats/${id}/clips/${number}/appearance`),
  applyAppearance: (id, number, body) =>
    request(`/api/chats/${id}/clips/${number}/appearance`, { method: "POST", body: JSON.stringify(body) }),
  audioPreview: (id, number) => request(`/api/chats/${id}/clips/${number}/audio-preview`, { method: "POST" }),
  applyAudioPreset: (id, number, preset, messageId = null) =>
    request(`/api/chats/${id}/clips/${number}/audio-preset`, {
      method: "POST",
      body: JSON.stringify(messageId ? { preset, message_id: messageId } : { preset }),
    }),
  promo: (id) => request(`/api/chats/${id}/promo`),
  savePromo: (id, plan) => request(`/api/chats/${id}/promo`, { method: "PUT", body: JSON.stringify({ plan }) }),
  renderPromo: (id, plan = null, platforms = null) =>
    request(`/api/chats/${id}/promo/render`, { method: "POST", body: JSON.stringify({ plan, platforms }) }),
  analyzePromoMusic: (id, assetId) =>
    request(`/api/chats/${id}/promo/analyze-music`, { method: "POST", body: JSON.stringify({ asset_id: assetId }) }),
  capturePromoPage: (id, body) =>
    request(`/api/chats/${id}/promo/capture`, { method: "POST", body: JSON.stringify(body) }),
  cancelScheduled: (id) => request(`/api/scheduled/${id}`, { method: "DELETE" }),
  reschedule: (id, at) => request(`/api/scheduled/${id}`, { method: "PATCH", body: JSON.stringify({ at }) }),
  schedule: () => request("/api/schedule"),
  dictate: async (blob) => {
    const res = await fetch("/api/dictate", {
      method: "POST", body: blob, headers: { "X-Clippy-Request": "1", "Content-Type": "application/octet-stream" } });
    let body = null;
    try { body = await res.json(); } catch { body = null; }
    if (!res.ok) throw failure(res.status, res.statusText, body);
    return body;
  },
  kit: () => request("/api/kit"),
  saveKit: (body) => request("/api/kit", { method: "PUT", body: JSON.stringify(body) }),
  removeKitFile: (slot) => request(`/api/kit/${slot}`, { method: "DELETE" }),
  kitFile: async (slot, file) => {
    const res = await fetch(`/api/kit/${slot}?name=${encodeURIComponent(file.name)}`, {
      method: "PUT", body: file, headers: { "X-Clippy-Request": "1", "Content-Type": "application/octet-stream" } });
    let body = null;
    try { body = await res.json(); } catch { body = null; }
    if (!res.ok) throw failure(res.status, res.statusText, body);
    return body;
  },
  results: () => request("/api/results"),
  refreshResults: () => request("/api/results/refresh", { method: "POST" }),
  playbook: () => request("/api/results/playbook"),
  syncResults: () => request("/api/results/sync", { method: "POST" }),
  resultsProfiles: () => request("/api/results/profiles"),
  saveResultsProfiles: (profiles) =>
    request("/api/results/profiles", { method: "PUT", body: JSON.stringify({ profiles }) }),
  resultsOverview: () => request("/api/results/overview"),
  importResultsCsv: (csv, platform) =>
    request("/api/results/import-csv", { method: "POST", body: JSON.stringify({ csv, platform }) }),
  watches: () => request("/api/watches"),
  addWatch: (body) => request("/api/watches", { method: "POST", body: JSON.stringify(body) }),
  toggleWatch: (id, enabled) => request(`/api/watches/${id}`, { method: "PATCH", body: JSON.stringify({ enabled }) }),
  checkWatch: (id) => request(`/api/watches/${id}/check`, { method: "POST" }),
  deleteWatch: (id) => request(`/api/watches/${id}`, { method: "DELETE" }),
  daily: () => request("/api/daily"),
  addDaily: (body) => request("/api/daily", { method: "POST", body: JSON.stringify(body) }),
  toggleDaily: (id, enabled) => request(`/api/daily/${id}`, { method: "PATCH", body: JSON.stringify({ enabled }) }),
  runDaily: (id) => request(`/api/daily/${id}/run`, { method: "POST" }),
  deleteDaily: (id) => request(`/api/daily/${id}`, { method: "DELETE" }),
  events: () => new EventSource("/api/events"),
};
