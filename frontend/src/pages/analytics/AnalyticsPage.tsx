import { useEffect, useState } from 'react'
import {
  Alert,
  Box,
  CircularProgress,
  MenuItem,
  Paper,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from '@mui/material'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { analyticsApi } from '../../api/analytics'
import type { AnalyticsCatalogue, AnalyticsReportDetail } from '../../api/analytics'
import { getErrorMessage } from '../../api/client'

type ReportRow = Record<string, unknown> & { model: string }
type ChartPoint = { label: string; [key: string]: string | number }
type ComparisonMode = 'all' | 'single' | 'compare'

const panelStyle = { p: 3, borderRadius: 3 }

const colours: Record<string, string> = {
  Baseline: '#D97706',
  Persistence: '#D97706',
  'Random Forest': '#5364CC',
  CNN: '#087F5B',
  'Gradient Boosting': '#AA46B1',
}

const scopeSettings: Record<string, { field: string; label: string }> = {
  classification: { field: 'scope', label: 'Consumption category' },
  household_performance: { field: 'household_id', label: 'Household' },
  electricity_cost: { field: 'tariff_type', label: 'Tariff type' },
}

const modelColour = (model: string) => colours[model] ?? '#64748B'
const unique = (values: string[]) => [...new Set(values)]
const isString = (value: unknown): value is string => typeof value === 'string'
const isNumber = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)

const formatValue = (value: number) => value.toLocaleString('en-GB', { maximumFractionDigits: 4 })

function asObject(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
}

// Convert different report formats into common model rows.
function normaliseReport(reportId: string, report: unknown): ReportRow[] {
  if (reportId !== 'classification') {
    return Array.isArray(report) ? report.map(asObject).filter((row): row is ReportRow => isString(row.model)) : []
  }

  return Object.entries(asObject(asObject(report).models)).flatMap(([model, value]) => {
    const result = asObject(value)
    const categories = asObject(result.classification_report)
    const rows: ReportRow[] = [{ ...asObject(result.metrics), model, scope: 'Overall' }]

    for (const scope of ['LOW', 'MEDIUM', 'HIGH']) {
      const metrics = asObject(categories[scope])
      if (Object.keys(metrics).length) rows.push({ ...metrics, model, scope })
    }
    return rows
  })
}

function metricLabel(metric: string): string {
  const abbreviations: Record<string, string> = {
    mae: 'MAE',
    rmse: 'RMSE',
    r2: 'R²',
    kwh: 'kWh',
    gbp: 'GBP',
    f1: 'F1',
    ms: 'ms',
  }

  return metric
    .replaceAll('_', ' ')
    .replace(/\b\w+/g, (word) => abbreviations[word.toLowerCase()] ?? word.charAt(0).toUpperCase() + word.slice(1))
}

function metricUnit(reportId: string, metric: string): string {
  if (metric.includes('percent') || (reportId === 'classification' && metric !== 'support')) return '%'
  if (metric.includes('latency_ms')) return 'ms'
  if (metric.includes('per_second')) return 'requests/s'
  if (['samples', 'requests', 'support', 'peak_intervals'].includes(metric)) return 'count'
  if (metric === 'r2' || metric.endsWith('_r2')) return 'unitless'
  if (metric.includes('gbp')) return 'GBP'
  return 'kWh'
}

function displayValue(reportId: string, metric: string, value: number): number {
  return reportId === 'classification' && metric !== 'support' ? value * 100 : value
}

type SelectOption = {
  value: string
  label: string
  disabled?: boolean
}

type SelectProps = {
  label: string
  value: string
  options: SelectOption[]
  onChange: (value: string) => void
}

// Shared dropdown for report, metric and model selection.
function Selection({ label, value, options, onChange }: SelectProps) {
  return (
    <TextField select fullWidth label={label} value={value} onChange={(event) => onChange(event.target.value)}>
      {options.map((option) => (
        <MenuItem key={option.value} value={option.value} disabled={option.disabled}>
          {option.label}
        </MenuItem>
      ))}
    </TextField>
  )
}

function optionsFrom(values: string[], label = (value: string) => value): SelectOption[] {
  return values.map((value) => ({ value, label: label(value) }))
}

function Loading() {
  return (
    <Box sx={{ textAlign: 'center', py: 5 }}>
      <CircularProgress />
    </Box>
  )
}

export default function AnalyticsPage() {
  const [catalogue, setCatalogue] = useState<AnalyticsCatalogue | null>(null)
  const [detail, setDetail] = useState<AnalyticsReportDetail | null>(null)
  const [reportId, setReportId] = useState('')
  const [catalogueError, setCatalogueError] = useState('')
  const [reportError, setReportError] = useState('')
  const [scope, setScope] = useState('')
  const [metric, setMetric] = useState('')
  const [mode, setMode] = useState<ComparisonMode>('all')
  const [modelA, setModelA] = useState('')
  const [modelB, setModelB] = useState('')

  // Load available evaluation reports.
  useEffect(() => {
    const controller = new AbortController()

    analyticsApi
      .getReports(controller.signal)
      .then((result) => {
        if (controller.signal.aborted) return
        setCatalogue(result)
        const available = result.reports.filter((report) => report.available)
        const initial = available.find((report) => report.report_id === 'regression') ?? available[0]
        if (initial) setReportId(initial.report_id)
      })
      .catch((error) => {
        if (!controller.signal.aborted) setCatalogueError(getErrorMessage(error))
      })

    return () => controller.abort()
  }, [])

  // Retrieve the selected report.
  useEffect(() => {
    if (!reportId) return
    const controller = new AbortController()

    analyticsApi
      .getReport(reportId, controller.signal)
      .then((result) => {
        if (!controller.signal.aborted) setDetail(result)
      })
      .catch((error) => {
        if (!controller.signal.aborted) setReportError(getErrorMessage(error))
      })

    return () => controller.abort()
  }, [reportId])

  function changeReport(value: string) {
    if (value === reportId) return
    setReportId(value)
    setDetail(null)
    setReportError('')
    setScope('')
    setMetric('')
    setMode('all')
    setModelA('')
    setModelB('')
  }

  // Derive report filters and selected models.
  const rows = detail ? normaliseReport(detail.report_id, detail.report) : []
  const scopeField = scopeSettings[reportId]?.field ?? ''
  const scopeLabel = scopeSettings[reportId]?.label ?? 'Tariff type'

  const scopes = scopeField ? unique(rows.map((row) => row[scopeField]).filter(isString)) : []

  const selectedScope = scopes.includes(scope) ? scope : (scopes[0] ?? '')
  const scopedRows = scopeField ? rows.filter((row) => row[scopeField] === selectedScope) : rows
  const models = unique(scopedRows.map((row) => row.model))

  const metrics = unique(
    scopedRows.flatMap((row) => Object.keys(row).filter((key) => key !== 'interval' && isNumber(row[key]))),
  )

  const selectedMetric = metrics.includes(metric) ? metric : (metrics[0] ?? '')
  const firstModel = models.includes(modelA) ? modelA : (models[0] ?? '')
  const secondModel =
    models.includes(modelB) && modelB !== firstModel ? modelB : (models.find((model) => model !== firstModel) ?? '')

  const selectedModels =
    mode === 'single' ? [firstModel] : mode === 'compare' ? [firstModel, secondModel].filter(Boolean) : models

  const visibleRows = scopedRows.filter((row) => selectedModels.includes(row.model))
  const unit = metricUnit(reportId, selectedMetric)
  const metricTitle = metricLabel(selectedMetric)

  const isTimeline = reportId === 'half_hour_performance'
  const isBenchmark = reportId === 'inference_benchmark'
  const grouped = isTimeline || isBenchmark
  const groupField = isTimeline ? 'time' : 'device'

  const series = selectedModels.map((model, index) => ({
    model,
    dataKey: `series_${index}`,
    colour: modelColour(model),
  }))

  // Prepare grouped or individual model chart data.
  const chartData: ChartPoint[] = []

  if (grouped) {
    const groups = unique(visibleRows.map((row) => row[groupField]).filter(isString)).sort()

    for (const group of groups) {
      const point: ChartPoint = { label: group }

      for (const item of series) {
        const row = visibleRows.find((value) => value.model === item.model && value[groupField] === group)
        const value = row?.[selectedMetric]
        if (isNumber(value)) point[item.dataKey] = displayValue(reportId, selectedMetric, value)
      }
      chartData.push(point)
    }
  } else {
    for (const row of visibleRows) {
      const value = row[selectedMetric]
      if (isNumber(value)) {
        chartData.push({
          label: row.model,
          value: displayValue(reportId, selectedMetric, value),
        })
      }
    }
  }

  const chartGrid = <CartesianGrid strokeDasharray="3 3" vertical={false} />
  const chartYAxis = <YAxis width={75} tickFormatter={formatValue} />
  const chartTooltip = (
    <Tooltip
      formatter={(value) => (typeof value === 'number' ? `${formatValue(value)} ${unit}` : String(value ?? ''))}
    />
  )
  const biasLine = selectedMetric.includes('bias') ? <ReferenceLine y={0} stroke="#64748B" /> : null

  return (
    <Stack spacing={3}>
      <Box>
        <Typography variant="h4">Model Analytics</Typography>
        <Typography color="text.secondary" sx={{ mt: 1 }}>
          Explore recorded model evaluation results and compare forecasting and classification performance.
        </Typography>
      </Box>

      {catalogueError && <Alert severity="error">{catalogueError}</Alert>}
      {!catalogue && !catalogueError && <Loading />}

      {catalogue && (
        <Paper sx={panelStyle}>
          <Stack spacing={2.5}>
            <Typography variant="h6">Evaluation report</Typography>

            <Selection
              label="Select report"
              value={reportId}
              onChange={changeReport}
              options={catalogue.reports.map((report) => ({
                value: report.report_id,
                label: report.title + (report.available ? '' : ' (Unavailable)'),
                disabled: !report.available,
              }))}
            />

            <Typography variant="caption" color="text.secondary">
              {catalogue.number_of_available_reports} of {catalogue.number_of_reports} evaluation reports available
            </Typography>

            {catalogue.number_of_available_reports === 0 && (
              <Alert severity="warning">No evaluation reports are available.</Alert>
            )}

            {detail && (
              <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', md: 'repeat(2, 1fr)' }, gap: 2 }}>
                {scopes.length > 0 && (
                  <Selection
                    label={scopeLabel}
                    value={selectedScope}
                    options={optionsFrom(scopes, (value) =>
                      value === 'Std' ? 'Standard' : value === 'ToU' ? 'Time of Use' : value,
                    )}
                    onChange={(value) => {
                      setScope(value)
                      setMetric('')
                    }}
                  />
                )}

                <Selection
                  label="Performance metric"
                  value={selectedMetric}
                  options={optionsFrom(metrics, metricLabel)}
                  onChange={setMetric}
                />

                <Selection
                  label="Comparison mode"
                  value={mode}
                  options={[
                    { value: 'all', label: 'All models' },
                    { value: 'single', label: 'Individual model' },
                    { value: 'compare', label: 'Compare two models', disabled: models.length < 2 },
                  ]}
                  onChange={(value) => setMode(value as ComparisonMode)}
                />

                {mode !== 'all' && (
                  <Selection label="Model" value={firstModel} options={optionsFrom(models)} onChange={setModelA} />
                )}

                {mode === 'compare' && (
                  <Selection
                    label="Compare with"
                    value={secondModel}
                    options={optionsFrom(models.filter((model) => model !== firstModel))}
                    onChange={setModelB}
                  />
                )}
              </Box>
            )}
          </Stack>
        </Paper>
      )}

      {reportError && <Alert severity="error">{reportError}</Alert>}
      {reportId && !detail && !reportError && <Loading />}

      {detail && chartData.length === 0 && (
        <Alert severity="warning">No numerical results are available for this selection.</Alert>
      )}

      {detail && chartData.length > 0 && (
        <Paper sx={panelStyle}>
          <Typography variant="h6">{detail.title}</Typography>
          <Typography color="text.secondary" sx={{ mb: 3 }}>
            {metricTitle} ({unit})
          </Typography>

          {isBenchmark && (
            <Alert severity="info" sx={{ mb: 3 }}>
              These are local inference benchmark results recorded on the development machine, not Azure endpoint
              response times. Missing model/device combinations were not benchmarked.
            </Alert>
          )}

          <Box sx={{ height: 380, minWidth: 0 }}>
            <ResponsiveContainer width="100%" height="100%">
              {isTimeline ? (
                <LineChart data={chartData}>
                  {chartGrid}
                  <XAxis dataKey="label" minTickGap={30} />
                  {chartYAxis}
                  {chartTooltip}
                  <Legend />
                  {biasLine}
                  {series.map((item) => (
                    <Line
                      key={item.model}
                      dataKey={item.dataKey}
                      name={item.model}
                      stroke={item.colour}
                      strokeWidth={2.5}
                      dot={false}
                      type="linear"
                      connectNulls={false}
                    />
                  ))}
                </LineChart>
              ) : (
                <BarChart data={chartData}>
                  {chartGrid}
                  <XAxis dataKey="label" interval={0} />
                  {chartYAxis}
                  {chartTooltip}
                  {biasLine}
                  {grouped ? (
                    <>
                      <Legend />
                      {series.map((item) => (
                        <Bar
                          key={item.model}
                          dataKey={item.dataKey}
                          name={item.model}
                          fill={item.colour}
                          radius={[4, 4, 0, 0]}
                        />
                      ))}
                    </>
                  ) : (
                    <Bar dataKey="value" name={metricTitle} radius={[4, 4, 0, 0]} maxBarSize={100}>
                      {chartData.map((point) => (
                        <Cell key={point.label} fill={modelColour(point.label)} />
                      ))}
                    </Bar>
                  )}
                </BarChart>
              )}
            </ResponsiveContainer>
          </Box>
        </Paper>
      )}

      {detail && visibleRows.length > 0 && (
        <Paper sx={panelStyle}>
          <Typography variant="h6" sx={{ mb: 2 }}>
            Numerical results
          </Typography>
          <TableContainer sx={{ maxHeight: 420 }}>
            <Table stickyHeader size="small">
              <TableHead>
                <TableRow>
                  <TableCell>Model</TableCell>
                  {grouped && <TableCell>{isTimeline ? 'Time' : 'Device'}</TableCell>}
                  <TableCell align="right">
                    {metricTitle} ({unit})
                  </TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {visibleRows.map((row, index) => {
                  const value = row[selectedMetric]
                  return (
                    <TableRow key={`${row.model}-${index}`} hover>
                      <TableCell>{row.model}</TableCell>
                      {grouped && <TableCell>{String(row[groupField] ?? '')}</TableCell>}
                      <TableCell align="right">
                        {typeof value === 'number'
                          ? formatValue(displayValue(reportId, selectedMetric, value))
                          : 'Not available'}
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </TableContainer>
        </Paper>
      )}
    </Stack>
  )
}
