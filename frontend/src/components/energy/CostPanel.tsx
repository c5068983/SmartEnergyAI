import { useState } from 'react'

import {
  Alert,
  Box,
  Button,
  Chip,
  LinearProgress,
  MenuItem,
  Paper,
  Stack,
  TextField,
  Typography,
} from '@mui/material'

import PaymentsRoundedIcon from '@mui/icons-material/PaymentsRounded'

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { energyApi } from '../../api/energy'
import { getErrorMessage } from '../../api/client'

import {
  MODEL_LABELS,
  MODEL_COLOURS,
} from '../../types/energy'

import type {
  HouseholdForecast,
  HouseholdCost,
} from '../../types/energy'


interface CostPanelProps {
  forecast: HouseholdForecast
}

type ChartType = 'tariff' | 'cost'


// ==================================================
// 1. FORMAT HALF-HOUR PERIODS
// ==================================================

function formatTime(index: number): string {
  const hour = Math.floor(index / 2)
  const minute = (index % 2) * 30

  return (
    String(hour).padStart(2, '0') +
    ':' +
    String(minute).padStart(2, '0')
  )
}


function formatPeriods(intervals: number[]): string {
  if (intervals.length === 0) return 'None'

  const sorted = [...new Set(intervals)].sort(
    (a, b) => a - b
  )

  const periods: string[] = []

  let start = sorted[0]
  let end = start

  for (const interval of sorted.slice(1)) {
    if (interval === end + 1) {
      end = interval
    } else {
      periods.push(
        `${formatTime(start)}–${formatTime(end + 1)}`
      )

      start = interval
      end = interval
    }
  }

  periods.push(
    `${formatTime(start)}–${formatTime(end + 1)}`
  )

  return periods.join(', ')
}


// ==================================================
// 2. COST PANEL
// ==================================================

export default function CostPanel({
  forecast,
}: CostPanelProps) {
  const [result, setResult] =
    useState<HouseholdCost | null>(null)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const [chartType, setChartType] =
    useState<ChartType>('tariff')


  // ==================================================
  // 3. REQUEST ELECTRICITY COST ESTIMATION
  // ==================================================

  async function estimateCosts() {
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await energyApi.getCosts(
        forecast.household_id,
        {
          forecast_date: forecast.forecast_date,
          split: forecast.dataset_split,
          model: forecast.selected_model,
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
  // 4. PREPARE MODEL COST RESULTS
  // ==================================================

  const estimates = (
    ['cnn', 'random_forest', 'baseline'] as const
  ).flatMap(model => {
    const estimate = result?.cost_estimates[model]

    return estimate
      ? [{ model, estimate }]
      : []
  })

  const chartData = (
    estimates[0]?.estimate.intervals ?? []
  ).map((interval, index) => {
    const point: Record<string, string | number> = {
      time: interval.time,
      tariff: interval.price_gbp_per_kwh * 100,
    }

    for (const { model, estimate } of estimates) {
      point[model] =
        estimate.intervals[index].cost_pence
    }

    return point
  })

  const tariff = result?.tariff_summary


  // ==================================================
  // 5. COST AND TARIFF INTERFACE
  // ==================================================

  return (
    <Paper sx={{ p: 3 }}>
      <Stack spacing={3}>

        <Box>
          <Typography variant="h6">
            Electricity tariffs and estimated costs
          </Typography>

          <Typography
            color="text.secondary"
            sx={{ mt: 1 }}
          >
            Estimate energy charges using historical
            electricity prices for the selected household.
          </Typography>
        </Box>

        <Box>
          <Button
            variant="contained"
            startIcon={<PaymentsRoundedIcon />}
            disabled={loading}
            onClick={() => void estimateCosts()}
          >
            {loading
              ? 'Calculating...'
              : result
                ? 'Recalculate costs'
                : 'Estimate electricity costs'}
          </Button>
        </Box>

        {loading && <LinearProgress />}

        {error && (
          <Alert severity="error">
            {error}
          </Alert>
        )}

        {result && tariff && (
          <>

            {/* Tariff information */}

            <Stack
              direction="row"
              spacing={1}
              sx={{
                alignItems: 'center',
                flexWrap: 'wrap',
              }}
            >
              <Chip
                color="primary"
                label={
                  result.tariff_type === 'Std'
                    ? 'Standard tariff'
                    : 'Time-of-Use tariff'
                }
              />

              <Chip
                variant="outlined"
                label={
                  tariff.has_price_variation
                    ? 'Variable prices'
                    : 'Constant prices'
                }
              />
            </Stack>


            {/* Electricity price summary */}

            <Box
              sx={{
                display: 'grid',
                gridTemplateColumns: {
                  xs: '1fr',
                  sm: 'repeat(3, minmax(0, 1fr))',
                },
                gap: 2,
              }}
            >

              {[
                {
                  label: 'Minimum electricity price',
                  value: tariff.minimum_price_gbp_per_kwh,
                },
                {
                  label: 'Maximum electricity price',
                  value: tariff.maximum_price_gbp_per_kwh,
                },
                {
                  label: 'Average electricity price',
                  value: tariff.average_price_gbp_per_kwh,
                },
              ].map(item => (
                <Box
                  key={item.label}
                  sx={{
                    p: 2,
                    border: 1,
                    borderColor: 'divider',
                    borderRadius: 2,
                  }}
                >
                  <Typography color="text.secondary">
                    {item.label}
                  </Typography>

                  <Typography
                    variant="h5"
                    sx={{
                      fontWeight: 700,
                      mt: 1,
                    }}
                  >
                    {(item.value * 100).toFixed(3)} p/kWh
                  </Typography>
                </Box>
              ))}

            </Box>


            {/* Cheapest and most expensive periods */}

            {tariff.has_price_variation ? (
              <Stack spacing={1.5}>

                <Alert severity="success">
                  Cheapest periods: {
                    formatPeriods(tariff.cheapest_intervals)
                  } GMT
                </Alert>

                <Alert severity="warning">
                  Most expensive periods: {
                    formatPeriods(
                      tariff.most_expensive_intervals
                    )
                  } GMT
                </Alert>

              </Stack>
            ) : (
              <Alert severity="info">
                Electricity prices are constant throughout
                this day. Rescheduling the same consumption
                will not reduce energy charges.
              </Alert>
            )}


            {/* Estimated cost for each forecasting model */}

            <Box
              sx={{
                display: 'grid',
                gridTemplateColumns: {
                  xs: '1fr',
                  md: estimates.length === 2
                    ? 'repeat(2, minmax(0, 1fr))'
                    : '1fr',
                },
                gap: 2,
              }}
            >

              {estimates.map(({ model, estimate }) => (
                <Box
                  key={model}
                  sx={{
                    p: 3,
                    border: 1,
                    borderColor: 'divider',
                    borderRadius: 2,
                    borderTop: `4px solid ${MODEL_COLOURS[model]}`,
                  }}
                >
                  <Stack spacing={2}>

                    <Typography variant="h6">
                      {MODEL_LABELS[model]}
                    </Typography>

                    <Typography color="text.secondary">
                      Estimated daily electricity cost
                    </Typography>

                    <Typography
                      variant="h4"
                      sx={{ fontWeight: 700 }}
                    >
                      £{estimate.summary.total_cost_gbp.toFixed(4)}
                    </Typography>

                    <Typography variant="body2">
                      Highest-cost interval:{' '}
                      {
                        estimate.intervals[
                          estimate.summary.highest_cost_interval
                        ].time
                      } GMT
                    </Typography>

                    <Typography
                      variant="subtitle2"
                      sx={{ fontWeight: 600 }}
                    >
                      Cost breakdown by tariff level
                    </Typography>

                    {Object.entries(
                      estimate.tariff_breakdown
                    ).map(([level, details]) => (
                      <Box
                        key={level}
                        sx={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          gap: 1,
                        }}
                      >
                        <Typography variant="body2">
                          {level.toUpperCase()}
                          {' · '}
                          {details.consumption_kwh.toFixed(3)} kWh
                        </Typography>

                        <Typography
                          variant="body2"
                          sx={{ fontWeight: 600 }}
                        >
                          £{details.cost_gbp.toFixed(4)}
                        </Typography>
                      </Box>
                    ))}

                  </Stack>
                </Box>
              ))}

            </Box>


            {/* Chart selection */}

            <TextField
              select
              label="Electricity chart"
              size="small"
              value={chartType}
              onChange={event =>
                setChartType(
                  event.target.value as ChartType
                )
              }
              sx={{ maxWidth: 350 }}
            >
              <MenuItem value="tariff">
                Electricity tariff schedule
              </MenuItem>

              <MenuItem value="cost">
                Predicted half-hour electricity costs
              </MenuItem>
            </TextField>


            {/* Tariff and cost charts */}

            <Box sx={{ height: 340, width: '100%' }}>

              <ResponsiveContainer
                width="100%"
                height="100%"
              >

                {chartType === 'tariff' ? (
                  <LineChart data={chartData}>

                    <CartesianGrid
                      strokeDasharray="3 3"
                    />

                    <XAxis
                      dataKey="time"
                      interval={5}
                      tick={{ fontSize: 11 }}
                    />

                    <YAxis
                      unit=" p/kWh"
                      domain={[0, 'auto']}
                    />

                    <Tooltip
                      formatter={value =>
                        typeof value === 'number'
                          ? `${value.toFixed(3)} p/kWh`
                          : String(value)
                      }
                    />

                    <Legend />

                    <Line
                      type="stepAfter"
                      dataKey="tariff"
                      name="Electricity price"
                      stroke="#D97706"
                      strokeWidth={2.5}
                      dot={false}
                      isAnimationActive={false}
                    />

                  </LineChart>

                ) : (

                  <BarChart data={chartData}>

                    <CartesianGrid
                      strokeDasharray="3 3"
                    />

                    <XAxis
                      dataKey="time"
                      interval={5}
                      tick={{ fontSize: 11 }}
                    />

                    <YAxis unit=" p" />

                    <Tooltip
                      formatter={value =>
                        typeof value === 'number'
                          ? `${value.toFixed(3)} p`
                          : String(value)
                      }
                    />

                    <Legend />

                    {estimates.map(({ model }) => (
                      <Bar
                        key={model}
                        dataKey={model}
                        name={MODEL_LABELS[model]}
                        fill={MODEL_COLOURS[model]}
                        radius={[3, 3, 0, 0]}
                        isAnimationActive={false}
                      />
                    ))}

                  </BarChart>
                )}

              </ResponsiveContainer>
            </Box>

            <Typography
              variant="caption"
              color="text.secondary"
            >
              Costs are calculated using historical electricity
              tariffs from 2013. Standing charges are not included.
              These are energy-charge estimates, not complete
              electricity bills.
            </Typography>

          </>
        )}

      </Stack>
    </Paper>
  )
}