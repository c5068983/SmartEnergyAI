import { apiRequest } from './client'

import type {
  DatasetSplit,
  ForecastModel,
} from '../types/energy'


export interface UserPreferences {
  preferred_model: ForecastModel
  preferred_household: string
  preferred_split: DatasetSplit
  daily_budget: number | null
  include_classification: boolean
  updated_at: string | null
}

export type PreferenceUpdate = Omit<
  UserPreferences,
  'updated_at'
>


export const preferencesApi = {

  getPreferences(signal?: AbortSignal) {

    return apiRequest<UserPreferences>(
      '/api/auth/preferences/',
      { signal },
    )
  },

  updatePreferences(preferences: PreferenceUpdate) {

    return apiRequest<UserPreferences>(
      '/api/auth/preferences/',
      {
        method: 'PATCH',
        body: preferences,
      },
    )
  },
}