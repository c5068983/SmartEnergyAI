import { useState } from 'react'

import {
  Alert,
  Box,
  Button,
  Checkbox,
  FormControlLabel,
  LinearProgress,
  MenuItem,
  Paper,
  Stack,
  TextField,
  Typography,
} from '@mui/material'

import TipsAndUpdatesRoundedIcon from '@mui/icons-material/TipsAndUpdatesRounded'

import HouseholdSelector from '../../components/energy/HouseholdSelector'
import ApplianceFields from '../../components/energy/ApplianceFields'
import RecommendationResult from '../../components/energy/RecommendationResult'

import { useHouseholdSelection } from '../../hooks/useHouseholdSelection'
import { usePreferences } from '../../context/preferencesContext'
import { energyApi } from '../../api/energy'
import { getErrorMessage } from '../../api/client'

import {
  DEFAULT_APPLIANCE,
  validateAppliance,
} from '../../utils/appliance'

import { MODEL_LABELS } from '../../types/energy'

import type {
  ApplianceDraft,
  ForecastModel,
  RecommendationResponse,
} from '../../types/energy'


const MODELS: ForecastModel[] = [
  'cnn',
  'random_forest',
  'baseline',
]


export default function RecommendationPage() {

  // ==================================================
  // 1. COMPONENT STATE
  // ==================================================
  const selection = useHouseholdSelection()
    const { preferences } = usePreferences()
  const [model, setModel] =
  useState<ForecastModel>(preferences.preferred_model)

const [budget, setBudget] = useState(
  preferences.daily_budget === null
    ? ''
    : String(preferences.daily_budget)
)

const [includeClassification, setIncludeClassification] =
  useState(preferences.include_classification)

  const [flexibleAppliance, setFlexibleAppliance] =
    useState(false)

  const [includeApplianceDetails, setIncludeApplianceDetails] =
    useState(true)

  const [appliance, setAppliance] =
    useState<ApplianceDraft>({
      ...DEFAULT_APPLIANCE,
    })

  const [saveHistory, setSaveHistory] = useState(false)

  const [result, setResult] =
    useState<RecommendationResponse | null>(null)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')


  // ==================================================
  // 2. GENERATE RECOMMENDATIONS
  // ==================================================

  function clearResult() {
    setResult(null)
    setError('')
  }

  async function generateRecommendations() {
    if (
      !selection.householdId ||
      !selection.forecastDate
    ) {
      return
    }

    clearResult()
    setLoading(true)

    try {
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
        throw new Error(
          'Daily budget must be a finite, non-negative amount.'
        )
      }

      const applianceParameters =
        flexibleAppliance && includeApplianceDetails
          ? validateAppliance(appliance)
          : null

      const response =
        await energyApi.generateRecommendations(
          selection.householdId,
          {
            forecast_date: selection.forecastDate,
            split: selection.split,
            model,
            daily_budget: dailyBudget,
            include_classification: includeClassification,
            flexible_appliance_available: flexibleAppliance,
            appliance: applianceParameters,
            save_history: saveHistory,
          }
        )

      setResult(response)
    } catch (error) {
      setError(getErrorMessage(error))
    } finally {
      setLoading(false)
    }
  }


  // ==================================================
  // 3. RECOMMENDATION INTERFACE
  // ==================================================

  return (
    <Stack spacing={3}>

      <Box>
        <Typography variant="h4">
          Intelligent Recommendations
        </Typography>

        <Typography
          color="text.secondary"
          sx={{ mt: 1 }}
        >
          Generate explainable energy advice using machine
          learning forecasts and Forward Chaining.
        </Typography>
      </Box>


      {/* Select household and forecast date */}

      <Paper sx={{ p: 3 }}>
        <Stack spacing={3}>

          <Typography variant="h6">
            Household selection
          </Typography>

          <HouseholdSelector
            selection={selection}
            disabled={loading}
            onChange={clearResult}
          />

        </Stack>
      </Paper>


      {/* Forecasting and reasoning preferences */}

      <Paper sx={{ p: 3 }}>
        <Stack spacing={3}>

          <Typography variant="h6">
            Energy management preferences
          </Typography>

          <Box
            sx={{
              display: 'grid',
              gridTemplateColumns: {
                xs: '1fr',
                sm: 'repeat(2, minmax(0, 1fr))',
              },
              gap: 2,
            }}
          >

            <TextField
              select
              label="Forecasting model"
              value={model}
              disabled={loading}
              onChange={event => {
                clearResult()

                setModel(
                  event.target.value as ForecastModel
                )
              }}
              fullWidth
            >
              {MODELS.map(value => (
                <MenuItem key={value} value={value}>
                  {MODEL_LABELS[value]}
                </MenuItem>
              ))}
            </TextField>

            <TextField
              label="Daily electricity budget (£)"
              type="number"
              value={budget}
              onChange={event => {
                clearResult()
                setBudget(event.target.value)
              }}
              disabled={loading}
              helperText="Optional — leave blank if no budget is required."
              fullWidth
            />

          </Box>

          <FormControlLabel
            control={
              <Checkbox
                checked={includeClassification}
                disabled={loading}
                onChange={event => {
                  clearResult()

                  setIncludeClassification(
                    event.target.checked
                  )
                }}
              />
            }
            label="Include Gradient Boosting classification and model agreement"
          />

          <FormControlLabel
            control={
              <Checkbox
                checked={flexibleAppliance}
                disabled={loading}
                onChange={event => {
                  clearResult()

                  setFlexibleAppliance(
                    event.target.checked
                  )
                }}
              />
            }
            label="I have an appliance that can be rescheduled within safe, permitted hours"
          />

          {flexibleAppliance && (
            <Stack spacing={2}>

              <FormControlLabel
                control={
                  <Checkbox
                    checked={includeApplianceDetails}
                    disabled={loading}
                    onChange={event => {
                      clearResult()

                      setIncludeApplianceDetails(
                        event.target.checked
                      )
                    }}
                  />
                }
                label="Include appliance operating details"
              />

              {includeApplianceDetails && (
                <ApplianceFields
                  value={appliance}
                  disabled={loading}
                  onChange={value => {
                    clearResult()
                    setAppliance(value)
                  }}
                />
              )}

            </Stack>
          )}

          <FormControlLabel
            control={
              <Checkbox
                checked={saveHistory}
                disabled={loading}
                onChange={event => {
                  clearResult()

                  setSaveHistory(
                    event.target.checked
                  )
                }}
              />
            }
            label="Save this result to my recommendation history"
          />

          <Box>

            <Button
              variant="contained"
              size="large"
              startIcon={<TipsAndUpdatesRoundedIcon />}
              disabled={
                loading ||
                selection.loading ||
                Boolean(selection.error) ||
                !selection.householdId ||
                !selection.forecastDate
              }
              onClick={
                () => void generateRecommendations()
              }
            >
              {loading
                ? 'Generating recommendations...'
                : 'Generate recommendations'}
            </Button>

          </Box>

          {loading && <LinearProgress />}

        </Stack>
      </Paper>


      {/* Request errors */}

      {error && (
        <Alert severity="error">
          {error}
        </Alert>
      )}


      {/* Explainable recommendation results */}

      {result && (
        <RecommendationResult result={result} />
      )}

    </Stack>
  )
}