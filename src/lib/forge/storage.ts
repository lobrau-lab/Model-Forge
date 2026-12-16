import { ModelArchitecture } from './types';

const STORAGE_KEY = 'modelforge.custom_architectures.v1';

export interface SavedArchitectureRecord {
  id: string;
  savedAt: string;
  arch: ModelArchitecture;
}

export function loadSavedArchitectures(): SavedArchitectureRecord[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveArchitectureToLibrary(arch: ModelArchitecture): SavedArchitectureRecord[] {
  const existing = loadSavedArchitectures();
  const id = `${arch.name.toLowerCase().replace(/[^a-z0-9-_]/g, '-')}-${Date.now().toString(36)}`;
  const record: SavedArchitectureRecord = {
    id,
    savedAt: new Date().toISOString(),
    arch: structuredClone(arch),
  };
  const updated = [record, ...existing.filter((r) => r.arch.name !== arch.name)].slice(0, 24);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  return updated;
}

export function deleteSavedArchitecture(id: string): SavedArchitectureRecord[] {
  const updated = loadSavedArchitectures().filter((r) => r.id !== id);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  return updated;
}
