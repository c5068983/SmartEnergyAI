import { createContext, useContext } from 'react'

import type {
  UserPreferences,
  PreferenceUpdate,
} from '../api/preferences'


interface PreferencesContextValue {
  preferences: UserPreferences
  savePreferences: (
    preferences: PreferenceUpdate,
  ) => Promise<UserPreferences>
  loadError: string
}


export const PreferencesContext =
  createContext<PreferencesContextValue | null>(null)


export function usePreferences() {

  const context = useContext(PreferencesContext)

  if (!context) {
    throw new Error(
      'usePreferences requires PreferencesProvider',
    )
  }

  return context
}