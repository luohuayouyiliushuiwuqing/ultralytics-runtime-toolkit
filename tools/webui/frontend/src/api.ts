export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export async function getJSON<T>(url: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(url, { headers: { "Content-Type": "application/json" }, ...options });
  if (!response.ok) {
    const text = await response.text();
    let message = text || response.statusText;
    try {
      const body = JSON.parse(text);
      message = body.detail || body.error || message;
    } catch {
      /* keep raw text */
    }
    if (response.status === 401) {
      window.dispatchEvent(new Event("webui:unauthorized"));
    }
    throw new ApiError(String(message), response.status);
  }
  return response.json() as Promise<T>;
}
