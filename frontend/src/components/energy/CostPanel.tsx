import { useState } from 'react'
import { Alert, Box, Button, Chip, LinearProgress, MenuItem, Paper, Stack, TextField, Typography } from '@mui/material'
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
import { MODEL_LABELS, MODEL_COLOURS } from '../../types/energy'
import type { HouseholdForecast, HouseholdCost } from '../../types/energy'

type ChartType = 'tariff' | 'cost'

const MODELS = ['cnn', 'random_forest', 'baseline'] as const

const cardStyle = {
  border: 1,
  borderColor: 'divider',
  borderRadius: 2,
}

const gridStyle = {
  display: 'grid',
  gap: 2,
}

const formatTime = (index: number) =>
  `${String(Math.floor(index / 2)).padStart(2, '0')}:${index % 2 === 0 ? '00' : '30'}`

const pounds = (value: number) => `£${value.toFixed(4)}`
const pence = (value: number) => `${(value * 100).toFixed(3)} p/kWh`

// Combine consecutive half-hour intervals into readable periods.
function formatPeriods(intervals: number[]): string {
  const sorted = [...new Set(intervals)].sort((a, b) => a - b)
  if (!sorted.length) return 'None'

  const periods: string[] = []
  let start = sorted[0]
  let end = start

  for (const interval of sorted.slice(1)) {
    if (interval === end + 1) {
      end = interval
    } else {
      periods.push(`${formatTime(start)}–${formatTime(end + 1)}`)
      start = end = interval
    }
  }

  periods.push(`${formatTime(start)}–${formatTime(end + 1)}`)
  return periods.join(', ')
}

function TariffSummary({ result }: { result: HouseholdCost }) {
  const tariff = result.tariff_summary

  const prices = [
    ['Minimum electricity price', tariff.minimum_price_gbp_per_kwh],
    ['Maximum electricity price', tariff.maximum_price_gbp_per_kwh],
    ['Average electricity price', tariff.average_price_gbp_per_kwh],
  ] as const

  return (
    <>
      <Stack direction="row" spacing={1} sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
        <Chip color="primary" label={result.tariff_type === 'Std' ? 'Standard tariff' : 'Time-of-Use tariff'} />
        <Chip variant="outlined" label={tariff.has_price_variation ? 'Variable prices' : 'Constant prices'} />
      </Stack>

      <Box
        sx={{
          ...gridStyle,
          gridTemplateColumns: { xs: '1fr', sm: 'repeat(3, minmax(0, 1fr))' },
        }}
      >
        {prices.map(([label, value]) => (
          <Box key={label} sx={{ ...cardStyle, p: 2 }}>
            <Typography color="text.secondary">{label}</Typography>
            <Typography variant="h5" sx={{ fontWeight: 700, mt: 1 }}>
              {pence(value)}
            </Typography>
          </Box>
        ))}
      </Box>

      {tariff.has_price_variation ? (
        <Stack spacing={1.5}>
          <Alert severity="success">Cheapest periods: {formatPeriods(tariff.cheapest_intervals)} GMT</Alert>
          <Alert severity="warning">Most expensive periods: {formatPeriods(tariff.most_expensive_intervals)} GMT</Alert>
        </Stack>
      ) : (
        <Alert severity="info">
          Electricity prices are constant throughout this day. Rescheduling the same consumption will not reduce energy
          charges.
        </Alert>
      )}
    </>
  )
}

function getEstimates(result: HouseholdCost) {
  return MODELS.flatMap((model) => {
    const estimate = result.cost_estimates[model]
    return estimate ? [{ model, estimate }] : []
  })
}

type Estimates = ReturnType<typeof getEstimates>

function ModelCostSummary({ estimates }: { estimates: Estimates }) {
  return (
    <Box
      sx={{
        ...gridStyle,
        gridTemplateColumns: {
          xs: '1fr',
          md: estimates.length === 2 ? 'repeat(2, minmax(0, 1fr))' : '1fr',
        },
      }}
    >
      {estimates.map(({ model, estimate }) => (
        <Box
          key={model}
          sx={{
            ...cardStyle,
            p: 3,
            borderTop: `4px solid ${MODEL_COLOURS[model]}`,
          }}
        >
          <Stack spacing={2}>
            <Typography variant="h6">{MODEL_LABELS[model]}</Typography>
            <Typography color="text.secondary">Estimated daily electricity cost</Typography>
            <Typography variant="h4" sx={{ fontWeight: 700 }}>
              {pounds(estimate.summary.total_cost_gbp)}
            </Typography>

            <Typography variant="body2">
              Highest-cost interval: {estimate.intervals[estimate.summary.highest_cost_interval].time} GMT
            </Typography>

            <Typography variant="subtitle2" sx={{ fontWeight: 600 }}>
              Cost breakdown by tariff level
            </Typography>

            {Object.entries(estimate.tariff_breakdown).map(([level, details]) => (
              <Box key={level} sx={{ display: 'flex', justifyContent: 'space-between', gap: 1 }}>
                <Typography variant="body2">
                  {level.toUpperCase()} · {details.consumption_kwh.toFixed(3)} kWh
                </Typography>
                <Typography variant="body2" sx={{ fontWeight: 600 }}>
                  {pounds(details.cost_gbp)}
                </Typography>
              </Box>
            ))}
          </Stack>
        </Box>
      ))}
    </Box>
  )
}

function CostChart({ estimates, chartType }: { estimates: Estimates; chartType: ChartType }) {
  const chartData = (estimates[0]?.estimate.intervals ?? []).map((interval, index) => ({
    time: interval.time,
    tariff: interval.price_gbp_per_kwh * 100,
    ...Object.fromEntries(estimates.map(({ model, estimate }) => [model, estimate.intervals[index].cost_pence])),
  }))

  const unit = chartType === 'tariff' ? 'p/kWh' : 'p'
  const grid = <CartesianGrid strokeDasharray="3 3" />
  const axis = <XAxis dataKey="time" interval={5} tick={{ fontSize: 11 }} />
  const tooltip = (
    <Tooltip formatter={(value) => (typeof value === 'number' ? `${value.toFixed(3)} ${unit}` : String(value))} />
  )

  return (
    <Box sx={{ height: 340, width: '100%' }}>
      <ResponsiveContainer width="100%" height="100%">
        {chartType === 'tariff' ? (
          <LineChart data={chartData}>
            {grid}
            {axis}
            <YAxis unit=" p/kWh" domain={[0, 'auto']} />
            {tooltip}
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
            {grid}
            {axis}
            <YAxis unit=" p" />
            {tooltip}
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
  )
}

export default function CostPanel({ forecast }: { forecast: HouseholdForecast }) {
  const [result, setResult] = useState<HouseholdCost | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [chartType, setChartType] = useState<ChartType>('tariff')

  async function estimateCosts() {
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const { household_id, forecast_date, dataset_split, selected_model } = forecast
      setResult(
        await energyApi.getCosts(household_id, {
          forecast_date,
          split: dataset_split,
          model: selected_model,
        }),
      )
    } catch (error) {
      setError(getErrorMessage(error))
    } finally {
      setLoading(false)
    }
  }

  const estimates = result ? getEstimates(result) : []

  return (
    <Paper sx={{ p: 3 }}>
      <Stack spacing={3}>
        <Box>
          <Typography variant="h6">Electricity tariffs and estimated costs</Typography>
          <Typography color="text.secondary" sx={{ mt: 1 }}>
            Estimate energy charges using historical electricity prices for the selected household.
          </Typography>
        </Box>

        <Box>
          <Button
            variant="contained"
            startIcon={<PaymentsRoundedIcon />}
            disabled={loading}
            onClick={() => void estimateCosts()}
          >
            {loading ? 'Calculating...' : result ? 'Recalculate costs' : 'Estimate electricity costs'}
          </Button>
        </Box>

        {loading && <LinearProgress />}
        {error && <Alert severity="error">{error}</Alert>}

        {result && result.tariff_summary && (
          <>
            <TariffSummary result={result} />
            <ModelCostSummary estimates={estimates} />

            <TextField
              select
              size="small"
              label="Electricity chart"
              value={chartType}
              sx={{ maxWidth: 350 }}
              onChange={(event) => setChartType(event.target.value as ChartType)}
            >
              <MenuItem value="tariff">Electricity tariff schedule</MenuItem>
              <MenuItem value="cost">Predicted half-hour electricity costs</MenuItem>
            </TextField>

            <CostChart estimates={estimates} chartType={chartType} />

            <Typography variant="caption" color="text.secondary">
              Costs are calculated using historical electricity tariffs from 2013. Standing charges are not included.
              These are energy-charge estimates, not complete electricity bills.
            </Typography>
          </>
        )}
      </Stack>
    </Paper>
  )
}
