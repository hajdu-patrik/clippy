import { api } from "./api.js";

export const state = {
  chats: [],
  current: null,
  messages: new Map(),
  clips: new Map(),
  sending: false,
  status: null,
  settings: { profile_links: [], post_slots: [] },
  accounts: null,
  llm: null,
};

export const currentChat = () => state.chats.find((c) => c.id === state.current);

export async function loadAccounts() {
  try { state.accounts = await api.accounts(); } catch { return state.accounts; }
  return state.accounts;
}

export async function loadSettings() {
  try { state.settings = await api.settings(); } catch { return state.settings; }
  return state.settings;
}
