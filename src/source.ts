/** Where model files come from: a URL prefix (with optional Cache Storage) or custom readers. */
export interface ModelSource {
  readText(name: string): Promise<string>;
  readBinary(name: string): Promise<ArrayBuffer>;
}

export interface UrlSourceOptions {
  fetch?: typeof fetch;
  /** Keep downloaded files in Cache Storage under this name (browsers only). */
  cacheName?: string;
  init?: RequestInit;
}

export function urlSource(base: string | URL, options: UrlSourceOptions = {}): ModelSource {
  const root = new URL(String(base).endsWith("/") ? String(base) : `${base}/`, globalThis.location?.href);
  const doFetch = options.fetch ?? globalThis.fetch.bind(globalThis);
  const cachePromise =
    options.cacheName && "caches" in globalThis ? globalThis.caches.open(options.cacheName) : undefined;

  async function get(name: string): Promise<Response> {
    const url = new URL(name, root);
    const cache = await cachePromise;
    const cached = await cache?.match(url);
    if (cached) return cached;
    const response = await doFetch(url, options.init);
    if (!response.ok) throw new Error(`failed to fetch ${url}: ${response.status} ${response.statusText}`);
    if (cache) {
      await cache.put(url, response.clone());
    }
    return response;
  }

  return {
    readText: async (name) => (await get(name)).text(),
    readBinary: async (name) => (await get(name)).arrayBuffer(),
  };
}
