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
  Tooltip as MuiTooltip,
  Typography,
} from '@mui/material'

import CategoryRoundedIcon from '@mui/icons-material/CategoryRounded'

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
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

import { CATEGORY_COLOURS } from '../../types/energy'

import type {
  ConsumptionCategory,
  HouseholdClassification,
  HouseholdForecast,
} from '../../types/energy'


interface ClassificationPanelProps {
  forecast: HouseholdForecast
}

type ChartType =
  | 'timeline'
  | 'distribution'
  | 'probabilities'

const CATEGORIES: ConsumptionCategory[] = [
  'LOW',
  'MEDIUM',
  'HIGH',
]


export default function ClassificationPanel({
  forecast,
}: ClassificationPanelProps) {

  // ==================================================
  // 1. COMPONENT STATE
  // ==================================================

  const [result, setResult] =
    useState<HouseholdClassification | null>(null)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const [chartType, setChartType] =
    useState<ChartType>('timeline')


  // ==================================================
  // 2. REQUEST CLASSIFICATION
  // ==================================================

  async function classifyConsumption() {
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response =
        await energyApi.getClassification(
          forecast.household_id,
          forecast.forecast_date,
          forecast.dataset_split
        )

      setResult(response)
    } catch (error) {
      setError(getErrorMessage(error))
    } finally {
      setLoading(false)
    }
  }


  // ==================================================
  // 3. PREPARE CHART DATA
  // ==================================================

  const distributionData = result
    ? CATEGORIES.map(category => ({
        category,
        count: result.class_distribution[category],
        percentage:
          result.summary.class_distribution_percent[category],
      }))
    : []

  const probabilityData = result
    ? result.intervals.map(interval => ({
        time: interval.time,
        LOW: interval.probabilities.LOW * 100,
        MEDIUM: interval.probabilities.MEDIUM * 100,
        HIGH: interval.probabilities.HIGH * 100,
      }))
    : []


  // ==================================================
  // 4. CLASSIFICATION INTERFACE
  // ==================================================

  return (
    <Paper sx={{ p: 3 }}>
      <Stack spacing={3}>

        <Box>
          <Typography variant="h6">
            Consumption classification
          </Typography>

          <Typography
            color="text.secondary"
            sx={{ mt: 1 }}
          >
            Predict relative LOW, MEDIUM and HIGH consumption
            periods using the Gradient Boosting classifier.
          </Typography>
        </Box>

        <Box>
          <Button
            variant="contained"
            startIcon={<CategoryRoundedIcon />}
            disabled={loading}
            onClick={() => void classifyConsumption()}
          >
            {loading
              ? 'Classifying...'
              : result
                ? 'Run classification again'
                : 'Classify consumption'}
          </Button>
        </Box>

        {loading && <LinearProgress />}

        {error && (
          <Alert severity="error">
            {error}
          </Alert>
        )}

        {result && (
          <>

            {/* Model information */}

            <Box
              sx={{
                display: 'flex',
                flexWrap: 'wrap',
                gap: 1,
              }}
            >
              <Chip
                color="primary"
                label="Gradient Boosting"
              />

              <Chip
                variant="outlined"
                label={
                  `Dominant category: ${result.summary.dominant_category}`
                }
              />

              <Chip
                variant="outlined"
                label="48 predictions"
              />
            </Box>


            {/* Class distribution summary */}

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

              {CATEGORIES.map(category => (
                <Box
                  key={category}
                  sx={{
                    p: 3,
                    border: 1,
                    borderColor: 'divider',
                    borderRadius: 2,
                    borderTop:
                      `4px solid ${CATEGORY_COLOURS[category]}`,
                  }}
                >
                  <Typography
                    sx={{
                      color: CATEGORY_COLOURS[category],
                      fontWeight: 700,
                    }}
                  >
                    {category}
                  </Typography>

                  <Typography
                    variant="h4"
                    sx={{
                      mt: 1,
                      fontWeight: 700,
                    }}
                  >
                    {result.class_distribution[category]}
                  </Typography>

                  <Typography
                    variant="body2"
                    color="text.secondary"
                  >
                    Half-hour intervals
                  </Typography>

                  <Typography sx={{ mt: 1 }}>
                    {
                      result.summary
                        .class_distribution_percent[category]
                        .toFixed(2)
                    }%
                  </Typography>
                </Box>
              ))}

            </Box>


            {/* Training-derived class thresholds */}

            <Box
              sx={{
                bgcolor: 'background.default',
                p: 2,
                borderRadius: 2,
              }}
            >
              <Typography
                variant="subtitle2"
                sx={{
                  mb: 1,
                  fontWeight: 600,
                }}
              >
                Training-derived classification thresholds
              </Typography>

              <Stack spacing={1}>

                <Typography variant="body2">
                  LOW: below approximately{' '}
                  {
                    result.class_thresholds
                      .lower_threshold_kwh.toFixed(4)
                  } kWh
                </Typography>

                <Typography variant="body2">
                  MEDIUM: approximately{' '}
                  {
                    result.class_thresholds
                      .lower_threshold_kwh.toFixed(4)
                  } to below{' '}
                  {
                    result.class_thresholds
                      .upper_threshold_kwh.toFixed(4)
                  } kWh
                </Typography>

                <Typography variant="body2">
                  HIGH: approximately{' '}
                  {
                    result.class_thresholds
                      .upper_threshold_kwh.toFixed(4)
                  } kWh or above
                </Typography>

              </Stack>
            </Box>


            {/* Predicted class probability */}

            <Box>
              <Typography color="text.secondary">
                Average predicted class probability
              </Typography>

              <Typography
                variant="h5"
                sx={{
                  mt: 1,
                  fontWeight: 700,
                }}
              >
                {
                  (
                    result.summary
                      .average_predicted_class_probability * 100
                  ).toFixed(2)
                }%
              </Typography>

              <Typography
                variant="caption"
                color="text.secondary"
              >
                This is the average probability assigned to
                the predicted categories, not measured
                classification accuracy.
              </Typography>
            </Box>


            {/* Classification chart selection */}

            <TextField
              select
              label="Classification visualisation"
              size="small"
              value={chartType}
              onChange={event =>
                setChartType(
                  event.target.value as ChartType
                )
              }
              sx={{ maxWidth: 350 }}
            >
              <MenuItem value="timeline">
                Consumption category timeline
              </MenuItem>

              <MenuItem value="distribution">
                Class distribution chart
              </MenuItem>

              <MenuItem value="probabilities">
                Class probability chart
              </MenuItem>
            </TextField>


            {/* 48-interval classification timeline */}

            {chartType === 'timeline' && (
              <Box>

                <Box
                  sx={{
                    display: 'grid',
                    gridTemplateColumns: {
                      xs: 'repeat(4, minmax(0, 1fr))',
                      sm: 'repeat(8, minmax(0, 1fr))',
                      lg: 'repeat(12, minmax(0, 1fr))',
                    },
                    gap: 1,
                  }}
                >

                  {result.intervals.map(interval => (
                    <MuiTooltip
                      key={interval.interval}
                      title={
                        `${interval.time} GMT — ` +
                        `${interval.category} — ` +
                        `Predicted class probability: ` +
                        `${(interval.confidence * 100).toFixed(2)}%`
                      }
                    >
                      <Box
                        sx={{
                          p: 1,
                          borderRadius: 1,
                          bgcolor:
                            CATEGORY_COLOURS[interval.category],
                          color: '#FFFFFF',
                          textAlign: 'center',
                        }}
                      >
                        <Typography variant="caption">
                          {interval.time}
                        </Typography>

                        <Typography
                          variant="caption"
                          sx={{
                            display: 'block',
                            fontWeight: 700,
                          }}
                        >
                          {interval.category}
                        </Typography>
                      </Box>
                    </MuiTooltip>
                  ))}

                </Box>

                <Typography
                  variant="caption"
                  color="text.secondary"
                  sx={{
                    display: 'block',
                    mt: 2,
                  }}
                >
                  Each block represents one half-hour interval.
                  Hover over a block to view the predicted
                  class probability.
                </Typography>

              </Box>
            )}


            {/* Class distribution chart */}

            {chartType === 'distribution' && (
              <Box sx={{ height: 320, width: '100%' }}>

                <ResponsiveContainer
                  width="100%"
                  height="100%"
                >
                  <BarChart data={distributionData}>

                    <CartesianGrid strokeDasharray="3 3" />

                    <XAxis dataKey="category" />

                    <YAxis
                      domain={[0, 48]}
                      allowDecimals={false}
                    />

                    <Tooltip />

                    <Bar
                      dataKey="count"
                      name="Half-hour intervals"
                      radius={[5, 5, 0, 0]}
                      isAnimationActive={false}
                    >
                      {distributionData.map(item => (
                        <Cell
                          key={item.category}
                          fill={CATEGORY_COLOURS[item.category]}
                        />
                      ))}
                    </Bar>

                  </BarChart>
                </ResponsiveContainer>

              </Box>
            )}


            {/* Class probability chart */}

            {chartType === 'probabilities' && (
              <Box sx={{ height: 340, width: '100%' }}>

                <ResponsiveContainer
                  width="100%"
                  height="100%"
                >
                  <LineChart data={probabilityData}>

                    <CartesianGrid strokeDasharray="3 3" />

                    <XAxis
                      dataKey="time"
                      interval={5}
                      tick={{ fontSize: 11 }}
                    />

                    <YAxis
                      domain={[0, 100]}
                      unit="%"
                    />

                    <Tooltip
                      formatter={value =>
                        typeof value === 'number'
                          ? `${value.toFixed(2)}%`
                          : String(value)
                      }
                    />

                    <Legend />

                    {CATEGORIES.map(category => (
                      <Line
                        key={category}
                        type="linear"
                        dataKey={category}
                        name={`${category} probability`}
                        stroke={CATEGORY_COLOURS[category]}
                        strokeWidth={2}
                        dot={false}
                        isAnimationActive={false}
                      />
                    ))}

                  </LineChart>
                </ResponsiveContainer>

              </Box>
            )}


            {/* High consumption periods */}

            {result.summary.high_consumption_expected ? (
              <Alert severity="info">
                Predicted HIGH consumption intervals start at:{' '}
                {result.summary.high_consumption_times.join(', ')}
                {' GMT.'}
              </Alert>
            ) : (
              <Alert severity="info">
                No HIGH consumption intervals are predicted
                for this day.
              </Alert>
            )}

            <Typography
              variant="caption"
              color="text.secondary"
            >
              {result.classification_note}
            </Typography>

          </>
        )}

      </Stack>
    </Paper>
  )
}