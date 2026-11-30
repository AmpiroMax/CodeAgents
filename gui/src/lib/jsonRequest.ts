export function jsonRequest(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export type ResponseError = (response: Response) => Promise<Error>;

export const rawTextError: ResponseError = async (response) => new Error(await response.text());

/** Endpoints share fetch and decoding, while each API keeps its error contract. */
export function createJsonClient(errorOf: ResponseError = rawTextError) {
  return async function request<T>(url: string, init?: RequestInit): Promise<T> {
    const response = await (init === undefined ? fetch(url) : fetch(url, init));
    if (!response.ok) throw await errorOf(response);
    return response.json() as Promise<T>;
  };
}

export async function deleteResource(
  url: string,
  errorOf: ResponseError = rawTextError,
): Promise<void> {
  const response = await fetch(url, { method: "DELETE" });
  if (!response.ok && response.status !== 404) throw await errorOf(response);
}

export async function optionalJson<T>(url: string, init?: RequestInit): Promise<T | null> {
  try {
    const response = await fetch(url, init);
    if (response.ok) return await response.json() as T;
  } catch {
    // Optional data is unavailable on network or decoding errors.
  }
  return null;
}
