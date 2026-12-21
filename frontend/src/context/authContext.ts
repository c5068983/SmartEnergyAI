import { createContext } from 'react'

import type {
  User,
  LoginCredentials,
  RegistrationCredentials,
} from '../api/auth'

export interface AuthContextValue {
  user: User | null
  loading: boolean
  sessionError: string | null
  login: (credentials: LoginCredentials) => Promise<void>
  register: (credentials: RegistrationCredentials) => Promise<void>
  logout: () => Promise<void>
  retrySession: () => Promise<void>
}

export const AuthContext = createContext<
  AuthContextValue | undefined
>(undefined)