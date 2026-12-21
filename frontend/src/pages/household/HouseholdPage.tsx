import { useState } from 'react'

import {
  Alert,
  Box,
  Button,
  Checkbox,
  Chip,
  FormControlLabel,
  LinearProgress,
  MenuItem,
  Paper,
  Stack,
  TextField,
  Typography,
} from '@mui/material'

import { usePreferences } from '../../context/preferencesContext'
import InsightsRoundedIcon from '@mui/icons-material/InsightsRounded'
import SaveRoundedIcon from '@mui/icons-material/SaveRounded'
import CostPanel from '../../components/energy/CostPanel'
import ClassificationPanel from '../../components/energy/ClassificationPanel'

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import HouseholdSelector from '../../components/energy/HouseholdSelector'

import { useHouseholdSelection } from '../../hooks/useHouseholdSelection'

import { energyApi } from '../../api/energy'
import { getErrorMessage } from '../../api/client'

import {
  MODEL_LABELS,
  MODEL_COLOURS,
} from '../../types/energy'

import type {
  ActualConsumption,
  ForecastSelection,
  HouseholdForecast,
  HouseholdHistory,
  ModelForecast,
} from '../../types/energy'


// ==================================================
// 1. FORECAST RESULT STRUCTURE
// ==================================================

interface ForecastResult {
  forecast: HouseholdForecast
  history: HouseholdHistory
  actual: ActualConsumption
}

type ChartUnit = 'kWh' | 'kW'


// ==================================================
// 2. HOUSEHOLD PAGE
// ==================================================

export default function HouseholdPage() {
  const selection = useHouseholdSelection()

  const { preferences } = usePreferences()
  const [model, setModel] =
  useState<ForecastSelection>(preferences.preferred_model)

  const [result, setResult] =
    useState<ForecastResult | null>(null)

  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)

  const [error, setError] = useState('')
  const [saveMessage, setSaveMessage] = useState('')

  const [chartUnit, setChartUnit] =
    useState<ChartUnit>('kWh')

  const [showActual, setShowActual] = useState(true)
  const [showHistory, setShowHistory] = useState(false)


  // ==================================================
  // 3. GENERATE FORECAST
  // ==================================================

  function clearForecast() {
    setResult(null)
    setSaved(false)
    setSaveMessage('')
    setError('')
  }

  async function generateForecast() {
    if (
      !selection.householdId ||
      !selection.forecastDate
    ) {
      return
    }

    clearForecast()
    setLoading(true)

    try {
      const householdId = selection.householdId
      const forecastDate = selection.forecastDate
      const split = selection.split

      const [forecast, history, actual] =
        await Promise.all([
          energyApi.getForecast(householdId, {
            forecast_date: forecastDate,
            split,
            model,
          }),

          energyApi.getHistory(
            householdId,
            forecastDate,
            split
          ),

          energyApi.getActualConsumption(
            householdId,
            forecastDate,
            split
          ),
        ])

      setResult({
        forecast,
        history,
        actual,
      })
    } catch (error) {
      setError(getErrorMessage(error))
    } finally {
      setLoading(false)
    }
  }


  // ==================================================
  // 4. SAVE FORECAST
  // ==================================================

  async function saveForecast() {
    if (!result || saved) return

    setSaving(true)
    setError('')

    try {
      const forecast = result.forecast

      await energyApi.saveForecast(
        forecast.household_id,
        {
          forecast_date: forecast.forecast_date,
          split: forecast.dataset_split,
          model: forecast.selected_model,
        }
      )

      setSaved(true)
      setSaveMessage(
        'Forecast saved to your energy history.'
      )
    } catch (error) {
      setError(getErrorMessage(error))
    } finally {
      setSaving(false)
    }
  }


  // ==================================================
  // 5. PREPARE CHART DATA
  // ==================================================

  const forecasts = Object.values(
    result?.forecast.forecasts ?? {}
  ).filter(
    (forecast): forecast is ModelForecast =>
      forecast !== undefined
  )

  const factor = chartUnit === 'kW' ? 2 : 1

  const chartData = result
    ? Array.from({ length: 48 }, (_, index) => {
        const hour = Math.floor(index / 2)
        const minute = (index % 2) * 30

        const time =
          String(hour).padStart(2, '0') +
          ':' +
          String(minute).padStart(2, '0')

        const point: Record<string, string | number> = {
          time,
          actual: result.actual.actual_consumption[index] * factor,
          history: result.history.history[index] * factor,
        }

        for (const forecast of forecasts) {
          point[forecast.model] =
            forecast.predictions[index] * factor
        }

        return point
      })
    : []

  const busy = loading || saving


  // ==================================================
  // 6. DASHBOARD INTERFACE
  // ==================================================

  return (
    <Stack spacing={3}>

      <Box>
        <Typography variant="h4">
          My Household
        </Typography>

        <Typography
          color="text.secondary"
          sx={{ mt: 1 }}
        >
          Explore historical household consumption and
          AI-powered electricity forecasts.
        </Typography>
      </Box>


      {/* Household and forecasting controls */}

      <Paper sx={{ p: 3 }}>
        <Stack spacing={3}>

          <HouseholdSelector
            selection={selection}
            disabled={busy}
            onChange={clearForecast}
          />

          <Box
            sx={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              gap: 2,
            }}
          >

            <TextField
              select
              label="Forecasting model"
              value={model}
              disabled={busy}
              onChange={event => {
                clearForecast()

                setModel(
                  event.target.value as ForecastSelection
                )
              }}
              sx={{
                minWidth: 260,
                flexGrow: 1,
              }}
            >
              {Object.entries(MODEL_LABELS).map(
                ([value, label]) => (
                  <MenuItem key={value} value={value}>
                    {label}
                  </MenuItem>
                )
              )}
            </TextField>

            <Button
              variant="contained"
              size="large"
              startIcon={<InsightsRoundedIcon />}
              disabled={
                busy ||
                selection.loading ||
                Boolean(selection.error) ||
                !selection.householdId ||
                !selection.forecastDate
              }
              onClick={() => void generateForecast()}
            >
              {loading
                ? 'Generating...'
                : 'Generate forecast'}
            </Button>

          </Box>

          {loading && <LinearProgress />}

        </Stack>
      </Paper>


      {error && (
        <Alert severity="error">
          {error}
        </Alert>
      )}

      {saveMessage && (
        <Alert severity="success">
          {saveMessage}
        </Alert>
      )}


      {result && (
        <>

          {/* Forecast information */}

          <Stack
            direction="row"
            spacing={1}
            sx={{
              flexWrap: 'wrap',
              alignItems: 'center',
            }}
          >
            <Chip label={result.forecast.household_id} />

            <Chip label={result.forecast.forecast_date} />

            <Chip
              label="48 half-hour intervals"
              variant="outlined"
            />
          </Stack>


          {/* Historical consumption summary */}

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

            <Paper sx={{ p: 3 }}>
              <Typography color="text.secondary">
                Previous day consumption
              </Typography>

              <Typography
                variant="h4"
                sx={{
                  mt: 1,
                  fontWeight: 700,
                }}
              >
                {result.history.previous_day_consumption_kwh.toFixed(3)} kWh
              </Typography>
            </Paper>

            <Paper sx={{ p: 3 }}>
              <Typography color="text.secondary">
                Actual forecast-day consumption
              </Typography>

              <Typography
                variant="h4"
                sx={{
                  mt: 1,
                  fontWeight: 700,
                }}
              >
                {result.actual.actual_total_kwh.toFixed(3)} kWh
              </Typography>

              <Typography
                variant="caption"
                color="text.secondary"
              >
                Historical evaluation only
              </Typography>
            </Paper>

          </Box>


          {/* Forecast summary for each selected model */}

          <Box
            sx={{
              display: 'grid',
              gridTemplateColumns: {
                xs: '1fr',
                md: forecasts.length === 2
                  ? 'repeat(2, minmax(0, 1fr))'
                  : '1fr',
              },
              gap: 2,
            }}
          >

            {forecasts.map(forecast => {
              const mae =
                forecast.predictions.reduce(
                  (total, value, index) =>
                    total + Math.abs(
                      value -
                      result.actual.actual_consumption[index]
                    ),
                  0
                ) / 48

              return (
                <Paper
                  key={forecast.model}
                  sx={{
                    p: 3,
                    borderTop: `4px solid ${MODEL_COLOURS[forecast.model]}`,
                  }}
                >
                  <Stack spacing={2}>

                    <Typography variant="h6">
                      {MODEL_LABELS[forecast.model]}
                    </Typography>

                    <Box>
                      <Typography color="text.secondary">
                        Predicted daily consumption
                      </Typography>

                      <Typography
                        variant="h4"
                        sx={{ fontWeight: 700 }}
                      >
                        {forecast.summary.total_consumption_kwh.toFixed(3)} kWh
                      </Typography>
                    </Box>

                    <Typography>
                      Peak half-hour average demand:{' '}
                      <strong>
                        {(forecast.summary.maximum_consumption_kwh * 2).toFixed(3)} kW
                      </strong>
                    </Typography>

                    <Typography>
                      Peak time:{' '}
                      <strong>
                        {
                          forecast.intervals[
                            forecast.summary.peak_interval
                          ].time
                        } GMT
                      </strong>
                    </Typography>

                    <Typography>
                      Daily forecast mean absolute error:{' '}
                      <strong>
                        {mae.toFixed(4)} kWh
                      </strong>
                    </Typography>

                  </Stack>
                </Paper>
              )
            })}

          </Box>


          {/* Interactive forecasting chart */}

          <Paper sx={{ p: 3 }}>
            <Stack spacing={2}>

              <Typography variant="h6">
                24-hour consumption forecast
              </Typography>

              <Box
                sx={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  gap: 2,
                  alignItems: 'center',
                }}
              >

                <TextField
                  select
                  size="small"
                  label="Chart unit"
                  value={chartUnit}
                  onChange={event =>
                    setChartUnit(
                      event.target.value as ChartUnit
                    )
                  }
                  sx={{ minWidth: 200 }}
                >
                  <MenuItem value="kWh">
                    Energy (kWh)
                  </MenuItem>

                  <MenuItem value="kW">
                    Average power (kW)
                  </MenuItem>
                </TextField>

                <FormControlLabel
                  control={
                    <Checkbox
                      checked={showActual}
                      onChange={event =>
                        setShowActual(event.target.checked)
                      }
                    />
                  }
                  label="Show actual consumption"
                />

                <FormControlLabel
                  control={
                    <Checkbox
                      checked={showHistory}
                      onChange={event =>
                        setShowHistory(event.target.checked)
                      }
                    />
                  }
                  label="Show previous day"
                />

              </Box>

              <Box sx={{ width: '100%', height: 360 }}>

                <ResponsiveContainer
                  width="100%"
                  height="100%"
                >
                  <LineChart data={chartData}>

                    <CartesianGrid
                      strokeDasharray="3 3"
                      stroke="#E5E7EB"
                    />

                    <XAxis
                      dataKey="time"
                      interval={5}
                      tick={{ fontSize: 11 }}
                    />

                    <YAxis
                      unit={` ${chartUnit}`}
                      domain={[0, 'auto']}
                      tick={{ fontSize: 11 }}
                    />

                    <Tooltip
                      formatter={value =>
                        typeof value === 'number'
                          ? `${value.toFixed(4)} ${chartUnit}`
                          : String(value)
                      }
                    />

                    <Legend />

                    {showActual && (
                      <Line
                        type="linear"
                        dataKey="actual"
                        name="Actual consumption"
                        stroke="#64748B"
                        strokeDasharray="5 5"
                        strokeWidth={2}
                        dot={false}
                      />
                    )}

                    {showHistory && (
                      <Line
                        type="linear"
                        dataKey="history"
                        name="Previous day"
                        stroke="#94A3B8"
                        strokeDasharray="3 3"
                        strokeWidth={2}
                        dot={false}
                      />
                    )}

                    {forecasts.map(forecast => (
                      <Line
                        key={forecast.model}
                        type="linear"
                        dataKey={forecast.model}
                        name={MODEL_LABELS[forecast.model]}
                        stroke={MODEL_COLOURS[forecast.model]}
                        strokeWidth={2.5}
                        dot={false}
                        isAnimationActive={false}
                      />
                    ))}

                  </LineChart>
                </ResponsiveContainer>

              </Box>

              <Typography
                variant="caption"
                color="text.secondary"
              >
                Actual consumption is displayed for retrospective
                evaluation only and is not used as a forecasting input.
                Power values represent half-hour average demand.
                Times are in GMT.
              </Typography>

            </Stack>
          </Paper>
          <ClassificationPanel
            key={
              `${result.forecast.household_id}-` +
              `${result.forecast.forecast_date}-` +
              result.forecast.dataset_split
            }
            forecast={result.forecast}
          />
          <CostPanel
            key={
              `${result.forecast.household_id}-` +
              `${result.forecast.forecast_date}-` +
              `${result.forecast.dataset_split}-` +
              result.forecast.selected_model
            }
            forecast={result.forecast}
          />
          {/* Save to personal history */}

          <Box
            sx={{
              display: 'flex',
              justifyContent: 'flex-end',
            }}
          >
            <Button
              variant="outlined"
              startIcon={<SaveRoundedIcon />}
              disabled={saving || saved}
              onClick={() => void saveForecast()}
            >
              {saved
                ? 'Forecast saved'
                : saving
                  ? 'Saving...'
                  : 'Save forecast'}
            </Button>
          </Box>

        </>
      )}

    </Stack>
  )
}