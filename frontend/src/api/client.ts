export class ApiError extends Error {
  readonly status: number
  readonly details: unknown

  constructor(message: string, status: number, details?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.details = details
  }
}

interface RequestOptions {
  method?: string
  body?: unknown
  signal?: AbortSignal
}

interface ApiEnvelope<T> {
  status: 'success'
  data: T
  message?: string
}

export function getErrorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'An unexpected error occurred.'
}

function extractMessage(data: unknown): string | undefined {
  if (typeof data === 'string') return data

  if (Array.isArray(data)) {
    return data.map(extractMessage).filter(Boolean).join(' ')
  }

  if (data && typeof data === 'object') {
    const record = data as Record<string, unknown>

    for (const key of ['errors', 'detail', 'message', 'error']) {
      const message = extractMessage(record[key])
      if (message) return message
    }

    return Object.values(record)
      .map(extractMessage)
      .filter(Boolean)
      .join(' ')
  }

  return undefined
}

async function getCsrfToken(
  signal?: AbortSignal
): Promise<string> {
  const result = await requestJson<{ csrf_token: string }>(
    '/api/auth/csrf/',
    { signal }
  )

  if (!result.csrf_token) {
    throw new Error('Could not obtain a CSRF token.')
  }

  return result.csrf_token
}

export async function requestJson<T>(
  path: string,
  options: RequestOptions = {}
): Promise<T> {
  const method = (options.method ?? 'GET').toUpperCase()

  const headers: Record<string, string> = {
    Accept: 'application/json',
  }

  if (!['GET', 'HEAD', 'OPTIONS'].includes(method)) {
    headers['X-CSRFToken'] = await getCsrfToken(options.signal)
  }

  if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json'
  }

  const response = await fetch(path, {
    method,
    headers,
    credentials: 'same-origin',
    body:
      options.body === undefined
        ? undefined
        : JSON.stringify(options.body),
    signal: options.signal,
  })

  const payload: unknown = await response.json().catch(() => null)

  if (!response.ok) {
    throw new ApiError(
      extractMessage(payload) ||
        `Request failed (${response.status}).`,
      response.status,
      payload
    )
  }

  if (payload === null && response.status !== 204) {
    throw new ApiError(
      'The server returned an invalid response.',
      response.status
    )
  }

  return payload as T
}

export async function apiRequest<T>(
  path: string,
  options: RequestOptions = {}
): Promise<T> {
  const response = await requestJson<ApiEnvelope<T>>(
    path,
    options
  )

  if (response.status !== 'success' || !('data' in response)) {
    throw new Error('Unexpected API response format.')
  }

  return response.data
}

export function buildQuery(
  parameters: Record<
    string,
    string | number | boolean | undefined | null
  >
): string {
  const query = new URLSearchParams()

  for (const [key, value] of Object.entries(parameters)) {
    if (value !== undefined && value !== null) {
      query.set(key, String(value))
    }
  }

  const result = query.toString()

  return result ? `?${result}` : ''
}