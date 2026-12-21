import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'

import {
  Alert,
  Box,
  Button,
  CircularProgress,
  Stack,
} from '@mui/material'

import { PreferencesContext } from './preferencesContext'

import { preferencesApi } from '../api/preferences'

import type {
  UserPreferences,
  PreferenceUpdate,
} from '../api/preferences'

import { getErrorMessage } from '../api/client'


const DEFAULT_PREFERENCES: UserPreferences = {
  preferred_model: 'cnn',
  preferred_household: '',
  preferred_split: 'test',
  daily_budget: null,
  include_classification: true,
  updated_at: null,
}


export default function PreferencesProvider({
  children,
}: {
  children: ReactNode
}) {

  const [preferences, setPreferences] =
    useState<UserPreferences | null>(null)

  const [loadError, setLoadError] = useState('')
  const [refresh, setRefresh] = useState(0)


  useEffect(() => {

    const controller = new AbortController()

    preferencesApi
      .getPreferences(controller.signal)
      .then(result => {

        if (!controller.signal.aborted) {
          setPreferences(result)
        }
      })
      .catch(error => {

        if (!controller.signal.aborted) {
          setLoadError(getErrorMessage(error))
          setPreferences(DEFAULT_PREFERENCES)
        }
      })

    return () => controller.abort()

  }, [refresh])


  async function savePreferences(
    values: PreferenceUpdate,
  ) {

    const result =
      await preferencesApi.updatePreferences(values)

    setPreferences(result)

    return result
  }


  if (!preferences) {

    return (
      <Box sx={{ textAlign: 'center', py: 6 }}>
        <CircularProgress />
      </Box>
    )
  }


  return (

    <PreferencesContext.Provider
      value={{
        preferences,
        savePreferences,
        loadError,
      }}
    >

      <Stack spacing={2}>

        {loadError && (

          <Alert
            severity="warning"
            action={
              <Button
                onClick={() => {
                  setPreferences(null)
                  setLoadError('')
                  setRefresh(value => value + 1)
                }}
              >
                Retry
              </Button>
            }
          >
            Preferences could not be loaded.
            Temporary defaults are being used.
          </Alert>

        )}

        {children}

      </Stack>

    </PreferencesContext.Provider>

  )
}