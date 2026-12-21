import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'

import {
  authApi,
  type User,
  type LoginCredentials,
  type RegistrationCredentials,
} from '../api/auth'

import { getErrorMessage } from '../api/client'
import { AuthContext } from './authContext'

export default function AuthProvider({
  children,
}: {
  children: ReactNode
}) {
  const [user, setUser] = useState<User | null>(null)
  const [loading, setLoading] = useState(true)

  const [sessionError, setSessionError] =
    useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()

    authApi
      .currentUser(controller.signal)
      .then((currentUser) => {
        if (!controller.signal.aborted) {
          setUser(currentUser)
          setSessionError(null)
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setSessionError(getErrorMessage(error))
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      })

    return () => controller.abort()
  }, [])

  async function login(credentials: LoginCredentials) {
    await authApi.login(credentials)

    const currentUser = await authApi.currentUser()

    if (!currentUser) {
      throw new Error(
        'Unable to establish an authenticated session.'
      )
    }

    setUser(currentUser)
    setSessionError(null)
  }

  async function register(
    credentials: RegistrationCredentials
  ) {
    await authApi.register(credentials)
  }

  async function logout() {
    await authApi.logout()

    setUser(null)
    setSessionError(null)
  }

  async function retrySession() {
    setLoading(true)

    try {
      const currentUser = await authApi.currentUser()

      setUser(currentUser)
      setSessionError(null)
    } catch (error) {
      setSessionError(getErrorMessage(error))
    } finally {
      setLoading(false)
    }
  }

  return (
    <AuthContext.Provider
      value={{
        user,
        loading,
        sessionError,
        login,
        register,
        logout,
        retrySession,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}