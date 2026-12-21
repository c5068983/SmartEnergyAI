import { useEffect, useState } from 'react'

import {
  Alert,
  Box,
  Button,
  FormControlLabel,
  MenuItem,
  Paper,
  Stack,
  Switch,
  TextField,
  Typography,
} from '@mui/material'

import { usePreferences } from '../../context/preferencesContext'
import { energyApi } from '../../api/energy'
import { getErrorMessage } from '../../api/client'

import type {
  DatasetSplit,
  ForecastModel,
  HouseholdList,
} from '../../types/energy'


export default function SettingsPage() {

  const {
    preferences,
    savePreferences,
    loadError,
  } = usePreferences()

  const [model, setModel] =
    useState(preferences.preferred_model)

  const [split, setSplit] =
    useState(preferences.preferred_split)

  const [household, setHousehold] =
    useState(preferences.preferred_household)

  const [budget, setBudget] = useState(
    preferences.daily_budget === null
      ? ''
      : String(preferences.daily_budget),
  )

  const [classification, setClassification] =
    useState(preferences.include_classification)

  const [households, setHouseholds] =
    useState<HouseholdList | null>(null)

  const [householdError, setHouseholdError] =
    useState('')

  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')


  // ==================================================
  // LOAD AVAILABLE HOUSEHOLDS
  // ==================================================

  useEffect(() => {

    const controller = new AbortController()

    energyApi
      .getHouseholds(split, controller.signal)
      .then(result => {

        if (!controller.signal.aborted) {
          setHouseholds(result)
        }
      })
      .catch(error => {

        if (!controller.signal.aborted) {
          setHouseholdError(getErrorMessage(error))
        }
      })

    return () => controller.abort()

  }, [split])


  // ==================================================
  // CHANGE DATASET SPLIT
  // ==================================================

  function changeSplit(value: DatasetSplit) {

    if (value === split) return

    setSplit(value)
    setHousehold('')
    setHouseholds(null)
    setHouseholdError('')
    setMessage('')
  }


  const availableHouseholds =
    households?.households ?? []

  const preferredHouseholdExists =
    availableHouseholds.some(
      item => item.household_id === household,
    )


  // ==================================================
  // SAVE USER PREFERENCES
  // ==================================================

  async function save() {

    setMessage('')
    setError('')

    const dailyBudget =
      budget.trim() === ''
        ? null
        : Number(budget)

    if (
      dailyBudget !== null &&
      (
        !Number.isFinite(dailyBudget) ||
        dailyBudget < 0
      )
    ) {

      setError(
        'Enter a valid non-negative daily budget.',
      )

      return
    }

    if (
      household &&
      !preferredHouseholdExists
    ) {

      setError(
        'Select a household available in the selected dataset.',
      )

      return
    }

    setSaving(true)

    try {

      await savePreferences({

        preferred_model: model,

        preferred_split: split,

        preferred_household: household,

        daily_budget: dailyBudget,

        include_classification: classification,

      })

      setMessage('Preferences saved successfully.')

    } catch (error) {

      setError(getErrorMessage(error))

    } finally {

      setSaving(false)
    }
  }


  // ==================================================
  // SETTINGS PAGE
  // ==================================================

  return (

    <Stack spacing={3}>

      <Box>

        <Typography variant="h4">
          Settings
        </Typography>

        <Typography
          color="text.secondary"
          sx={{ mt: 1 }}
        >
          Personalise your energy forecasting and
          recommendation experience.
        </Typography>

      </Box>

      {error && (

        <Alert severity="error">
          {error}
        </Alert>

      )}

      {message && (

        <Alert severity="success">
          {message}
        </Alert>

      )}


      {/* Forecasting preferences */}

      <Paper sx={{ p: 3, borderRadius: 3 }}>

        <Stack spacing={3}>

          <Typography variant="h6">
            Forecasting preferences
          </Typography>


          {/* Preferred model */}

          <TextField
            select
            fullWidth
            label="Preferred model"
            value={model}
            disabled={saving}
            onChange={event => {

              setModel(
                event.target.value as ForecastModel,
              )

              setMessage('')
            }}
          >

            <MenuItem value="cnn">
              CNN
            </MenuItem>

            <MenuItem value="random_forest">
              Random Forest
            </MenuItem>

            <MenuItem value="baseline">
              Persistence Baseline
            </MenuItem>

          </TextField>


          {/* Preferred dataset */}

          <TextField
            select
            fullWidth
            label="Preferred dataset split"
            value={split}
            disabled={saving}
            onChange={event =>
              changeSplit(
                event.target.value as DatasetSplit,
              )
            }
          >

            <MenuItem value="train">
              Training
            </MenuItem>

            <MenuItem value="validation">
              Validation
            </MenuItem>

            <MenuItem value="test">
              Test
            </MenuItem>

          </TextField>


          {/* Preferred household */}

          <TextField
            select
            fullWidth
            label="Preferred household"
            value={household}
            disabled={saving || households === null}
            onChange={event => {

              setHousehold(event.target.value)
              setMessage('')
            }}
          >

            <MenuItem value="">
              No preference
            </MenuItem>

            {household && !preferredHouseholdExists && (

              <MenuItem
                value={household}
                disabled
              >
                {household} (Unavailable)
              </MenuItem>

            )}

            {availableHouseholds.map(item => (

              <MenuItem
                key={item.household_id}
                value={item.household_id}
              >
                {item.household_id}
              </MenuItem>

            ))}

          </TextField>

          {households === null && !householdError && (

            <Typography
              variant="body2"
              color="text.secondary"
            >
              Loading available households...
            </Typography>

          )}

          {householdError && (

            <Alert severity="warning">
              {householdError}
            </Alert>

          )}

        </Stack>

      </Paper>


      {/* Energy management preferences */}

      <Paper sx={{ p: 3, borderRadius: 3 }}>

        <Stack spacing={3}>

          <Typography variant="h6">
            Energy management preferences
          </Typography>


          {/* Daily budget */}

          <TextField
            fullWidth
            type="number"
            label="Default daily budget (£)"
            value={budget}
            disabled={saving}
            helperText="Leave empty if you do not have a daily budget."
            onChange={event => {

              setBudget(event.target.value)
              setMessage('')
            }}
          />


          {/* Classification preference */}

          <FormControlLabel
            label="Include AI consumption classification"
            control={

              <Switch
                checked={classification}
                disabled={saving}
                onChange={event => {

                  setClassification(event.target.checked)
                  setMessage('')
                }}
              />

            }
          />

        </Stack>

      </Paper>


      {/* Save preferences */}

      <Stack
        direction="row"
        sx={{ justifyContent: 'flex-end' }}
      >

        <Button
          variant="contained"
          disabled={
            saving ||
            Boolean(loadError) ||
            households === null
          }
          onClick={save}
        >
          {saving ? 'Saving...' : 'Save preferences'}
        </Button>

      </Stack>

    </Stack>

  )
}