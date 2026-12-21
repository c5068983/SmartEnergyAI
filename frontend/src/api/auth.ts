import { ApiError, requestJson } from './client'

export interface User {
  id: number
  username: string
  email?: string
  first_name?: string
  last_name?: string
  is_staff?: boolean
}

export interface LoginCredentials {
  username: string
  password: string
}

export interface RegistrationCredentials extends LoginCredentials {
  email: string
}

interface UserResponse {
  user: User
}

export const authApi = {
  async currentUser(signal?: AbortSignal): Promise<User | null> {
    try {
      const response = await requestJson<UserResponse>(
        '/api/auth/me/',
        { signal }
      )

      return response.user
    } catch (error) {
      if (
        error instanceof ApiError &&
        [401, 403].includes(error.status)
      ) {
        return null
      }

      throw error
    }
  },

  async login(credentials: LoginCredentials): Promise<void> {
    await requestJson('/api/auth/login/', {
      method: 'POST',
      body: credentials,
    })
  },

  async register(credentials: RegistrationCredentials): Promise<void> {
    await requestJson('/api/auth/register/', {
      method: 'POST',
      body: credentials,
    })
  },

  async logout(): Promise<void> {
    await requestJson('/api/auth/logout/', {
      method: 'POST',
      body: {},
    })
  },
}