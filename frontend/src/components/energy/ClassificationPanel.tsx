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
import type { ConsumptionCategory, HouseholdClassification, HouseholdForecast } from '../../types/energy'

type ChartType = 'timeline' | 'distribution' | 'probabilities'

const CATEGORIES: ConsumptionCategory[] = ['LOW', 'MEDIUM', 'HIGH']

const CHART_OPTIONS = [
  { value: 'timeline', label: 'Consumption category timeline' },
  { value: 'distribution', label: 'Class distribution chart' },
  { value: 'probabilities', label: 'Class probability chart' },
]

const percentage = (value: number) => `${(value * 100).toFixed(2)}%`

function CategorySummary({ result }: { result: HouseholdClassification }) {
  return (
    <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', sm: 'repeat(3, minmax(0, 1fr))' }, gap: 2 }}>
      {CATEGORIES.map((category) => (
        <Box
          key={category}
          sx={{
            p: 3,
            border: 1,
            borderColor: 'divider',
            borderRadius: 2,
            borderTop: `4px solid ${CATEGORY_COLOURS[category]}`,
          }}
        >
          <Typography sx={{ color: CATEGORY_COLOURS[category], fontWeight: 700 }}>{category}</Typography>
          <Typography variant="h4" sx={{ mt: 1, fontWeight: 700 }}>
            {result.class_distribution[category]}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            Half-hour intervals
          </Typography>
          <Typography sx={{ mt: 1 }}>{result.summary.class_distribution_percent[category].toFixed(2)}%</Typography>
        </Box>
      ))}
    </Box>
  )
}

function ClassificationThresholds({ result }: { result: HouseholdClassification }) {
  const lower = result.class_thresholds.lower_threshold_kwh.toFixed(4)
  const upper = result.class_thresholds.upper_threshold_kwh.toFixed(4)

  const descriptions = [
    `LOW: below approximately ${lower} kWh`,
    `MEDIUM: approximately ${lower} to below ${upper} kWh`,
    `HIGH: approximately ${upper} kWh or above`,
  ]

  return (
    <Box sx={{ bgcolor: 'background.default', p: 2, borderRadius: 2 }}>
      <Typography variant="subtitle2" sx={{ mb: 1, fontWeight: 600 }}>
        Training-derived classification thresholds
      </Typography>
      <Stack spacing={1}>
        {descriptions.map((description) => (
          <Typography key={description} variant="body2">
            {description}
          </Typography>
        ))}
      </Stack>
    </Box>
  )
}

function CategoryTimeline({ result }: { result: HouseholdClassification }) {
  return (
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
        {result.intervals.map((interval) => (
          <MuiTooltip
            key={interval.interval}
            title={`${interval.time} GMT — ${interval.category} — Predicted class probability: ${percentage(interval.confidence)}`}
          >
            <Box
              sx={{
                p: 1,
                borderRadius: 1,
                textAlign: 'center',
                bgcolor: CATEGORY_COLOURS[interval.category],
                color: '#FFFFFF',
              }}
            >
              <Typography variant="caption">{interval.time}</Typography>
              <Typography variant="caption" sx={{ display: 'block', fontWeight: 700 }}>
                {interval.category}
              </Typography>
            </Box>
          </MuiTooltip>
        ))}
      </Box>
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 2 }}>
        Each block represents one half-hour interval. Hover over a block to view the predicted class probability.
      </Typography>
    </Box>
  )
}

function ClassificationChart({ result, chartType }: { result: HouseholdClassification; chartType: ChartType }) {
  if (chartType === 'timeline') return <CategoryTimeline result={result} />

  const distributionData = CATEGORIES.map((category) => ({
    category,
    count: result.class_distribution[category],
    percentage: result.summary.class_distribution_percent[category],
  }))

  const probabilityData = result.intervals.map((interval) => ({
    time: interval.time,
    LOW: interval.probabilities.LOW * 100,
    MEDIUM: interval.probabilities.MEDIUM * 100,
    HIGH: interval.probabilities.HIGH * 100,
  }))

  return (
    <Box sx={{ height: chartType === 'distribution' ? 320 : 340, width: '100%' }}>
      <ResponsiveContainer width="100%" height="100%">
        {chartType === 'distribution' ? (
          <BarChart data={distributionData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="category" />
            <YAxis domain={[0, 48]} allowDecimals={false} />
            <Tooltip />
            <Bar dataKey="count" name="Half-hour intervals" radius={[5, 5, 0, 0]} isAnimationActive={false}>
              {distributionData.map(({ category }) => (
                <Cell key={category} fill={CATEGORY_COLOURS[category]} />
              ))}
            </Bar>
          </BarChart>
        ) : (
          <LineChart data={probabilityData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="time" interval={5} tick={{ fontSize: 11 }} />
            <YAxis domain={[0, 100]} unit="%" />
            <Tooltip formatter={(value) => (typeof value === 'number' ? `${value.toFixed(2)}%` : String(value))} />
            <Legend />
            {CATEGORIES.map((category) => (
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
        )}
      </ResponsiveContainer>
    </Box>
  )
}

export default function ClassificationPanel({ forecast }: { forecast: HouseholdForecast }) {
  const [result, setResult] = useState<HouseholdClassification | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [chartType, setChartType] = useState<ChartType>('timeline')

  async function classifyConsumption() {
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const { household_id, forecast_date, dataset_split } = forecast
      setResult(await energyApi.getClassification(household_id, forecast_date, dataset_split))
    } catch (error) {
      setError(getErrorMessage(error))
    } finally {
      setLoading(false)
    }
  }

  return (
    <Paper sx={{ p: 3 }}>
      <Stack spacing={3}>
        <Box>
          <Typography variant="h6">Consumption classification</Typography>
          <Typography color="text.secondary" sx={{ mt: 1 }}>
            Predict relative LOW, MEDIUM and HIGH consumption periods using the Gradient Boosting classifier.
          </Typography>
        </Box>

        <Box>
          <Button
            variant="contained"
            startIcon={<CategoryRoundedIcon />}
            disabled={loading}
            onClick={() => void classifyConsumption()}
          >
            {loading ? 'Classifying...' : result ? 'Run classification again' : 'Classify consumption'}
          </Button>
        </Box>

        {loading && <LinearProgress />}
        {error && <Alert severity="error">{error}</Alert>}

        {result && (
          <>
            <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1 }}>
              <Chip color="primary" label="Gradient Boosting" />
              <Chip variant="outlined" label={`Dominant category: ${result.summary.dominant_category}`} />
              <Chip variant="outlined" label="48 predictions" />
            </Box>

            <CategorySummary result={result} />
            <ClassificationThresholds result={result} />

            <Box>
              <Typography color="text.secondary">Average predicted class probability</Typography>
              <Typography variant="h5" sx={{ mt: 1, fontWeight: 700 }}>
                {percentage(result.summary.average_predicted_class_probability)}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                This is the average probability assigned to the predicted categories, not measured classification
                accuracy.
              </Typography>
            </Box>

            <TextField
              select
              size="small"
              label="Classification visualisation"
              value={chartType}
              sx={{ maxWidth: 350 }}
              onChange={(event) => setChartType(event.target.value as ChartType)}
            >
              {CHART_OPTIONS.map(({ value, label }) => (
                <MenuItem key={value} value={value}>
                  {label}
                </MenuItem>
              ))}
            </TextField>

            <ClassificationChart result={result} chartType={chartType} />

            <Alert severity="info">
              {result.summary.high_consumption_expected
                ? `Predicted HIGH consumption intervals start at: ${result.summary.high_consumption_times.join(', ')} GMT.`
                : 'No HIGH consumption intervals are predicted for this day.'}
            </Alert>

            <Typography variant="caption" color="text.secondary">
              {result.classification_note}
            </Typography>
          </>
        )}
      </Stack>
    </Paper>
  )
}
