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
import type {
  AnalyticsCatalogue,
  AnalyticsReportDetail,
} from '../../api/analytics'

import { getErrorMessage } from '../../api/client'


type ReportRow = Record<string, unknown> & {
  model: string
}

type ChartPoint = {
  label: string
  [key: string]: string | number
}

type ComparisonMode = 'all' | 'single' | 'compare'


// ==================================================
// REPORT NORMALISATION
// ==================================================

function asObject(value: unknown): Record<string, unknown> {
  if (
    typeof value === 'object' &&
    value !== null &&
    !Array.isArray(value)
  ) {
    return value as Record<string, unknown>
  }

  return {}
}


function normaliseReport(
  reportId: string,
  report: unknown,
): ReportRow[] {

  if (reportId === 'classification') {

    const models = asObject(asObject(report).models)

    const rows: ReportRow[] = []

    for (const [model, value] of Object.entries(models)) {

      const result = asObject(value)

      rows.push({
        ...asObject(result.metrics),
        model,
        scope: 'Overall',
      })

      const classificationReport = asObject(
        result.classification_report,
      )

      for (const category of ['LOW', 'MEDIUM', 'HIGH']) {

        const metrics = asObject(
          classificationReport[category],
        )

        if (Object.keys(metrics).length > 0) {
          rows.push({
            ...metrics,
            model,
            scope: category,
          })
        }
      }
    }

    return rows
  }

  if (!Array.isArray(report)) {
    return []
  }

  const rows: ReportRow[] = []

  for (const item of report) {

    const row = asObject(item)

    if (typeof row.model === 'string') {
      rows.push({
        ...row,
        model: row.model,
      })
    }
  }

  return rows
}


// ==================================================
// METRIC FORMATTING
// ==================================================

function metricLabel(metric: string): string {

  return metric
    .replaceAll('_', ' ')
    .replace(/\b\w/g, char => char.toUpperCase())
    .replace(/\bMae\b/g, 'MAE')
    .replace(/\bRmse\b/g, 'RMSE')
    .replace(/\bR2\b/g, 'R²')
    .replace(/\bKwh\b/g, 'kWh')
    .replace(/\bGbp\b/g, 'GBP')
    .replace(/\bF1\b/g, 'F1')
    .replace(/\bMs\b/g, 'ms')
}


function metricUnit(
  reportId: string,
  metric: string,
): string {

  if (
    metric.includes('percent') ||
    (
      reportId === 'classification' &&
      metric !== 'support'
    )
  ) {
    return '%'
  }

  if (metric.includes('latency_ms')) {
    return 'ms'
  }

  if (metric.includes('per_second')) {
    return 'requests/s'
  }

  if (
    ['samples', 'requests', 'support', 'peak_intervals']
      .includes(metric)
  ) {
    return 'count'
  }

  if (metric === 'r2' || metric.endsWith('_r2')) {
    return 'unitless'
  }

  if (metric.includes('gbp')) {
    return 'GBP'
  }

  return 'kWh'
}


function displayValue(
  reportId: string,
  metric: string,
  value: number,
): number {

  if (
    reportId === 'classification' &&
    metric !== 'support'
  ) {
    return value * 100
  }

  return value
}


function formatValue(value: number): string {

  return value.toLocaleString('en-GB', {
    maximumFractionDigits: 4,
  })
}


function modelColour(model: string): string {

  const colours: Record<string, string> = {
    Baseline: '#D97706',
    Persistence: '#D97706',
    'Random Forest': '#5364CC',
    CNN: '#087F5B',
    'Gradient Boosting': '#AA46B1',
  }

  return colours[model] ?? '#64748B'
}


function unique(values: string[]): string[] {
  return [...new Set(values)]
}


// ==================================================
// MAIN ANALYTICS PAGE
// ==================================================

export default function AnalyticsPage() {

  const [catalogue, setCatalogue] =
    useState<AnalyticsCatalogue | null>(null)

  const [detail, setDetail] =
    useState<AnalyticsReportDetail | null>(null)

  const [reportId, setReportId] = useState('')

  const [catalogueError, setCatalogueError] =
    useState('')

  const [reportError, setReportError] = useState('')

  const [scope, setScope] = useState('')
  const [metric, setMetric] = useState('')

  const [mode, setMode] =
    useState<ComparisonMode>('all')

  const [modelA, setModelA] = useState('')
  const [modelB, setModelB] = useState('')


  // Load the catalogue.

  useEffect(() => {

    const controller = new AbortController()

    analyticsApi.getReports(controller.signal)
      .then(result => {

        if (controller.signal.aborted) return

        setCatalogue(result)

        const available = result.reports.filter(
          report => report.available,
        )

        const initialReport = available.find(
          report => report.report_id === 'regression',
        ) ?? available[0]

        if (initialReport) {
          setReportId(initialReport.report_id)
        }
      })
      .catch(error => {

        if (!controller.signal.aborted) {
          setCatalogueError(getErrorMessage(error))
        }
      })

    return () => controller.abort()

  }, [])


  // Load a selected report.

  useEffect(() => {

    if (!reportId) return

    const controller = new AbortController()

    analyticsApi
      .getReport(reportId, controller.signal)
      .then(result => {

        if (!controller.signal.aborted) {
          setDetail(result)
        }
      })
      .catch(error => {

        if (!controller.signal.aborted) {
          setReportError(getErrorMessage(error))
        }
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


  // ==================================================
  // REPORT FILTERS
  // ==================================================

  const rows = detail
    ? normaliseReport(detail.report_id, detail.report)
    : []

  const scopeField =
    reportId === 'classification'
      ? 'scope'
      : reportId === 'household_performance'
        ? 'household_id'
        : reportId === 'electricity_cost'
          ? 'tariff_type'
          : ''

  const scopeLabel =
    reportId === 'classification'
      ? 'Consumption category'
      : reportId === 'household_performance'
        ? 'Household'
        : 'Tariff type'

  const scopes = scopeField
    ? unique(
        rows
          .map(row => row[scopeField])
          .filter(
            (value): value is string =>
              typeof value === 'string',
          ),
      )
    : []

  const selectedScope = scopes.includes(scope)
    ? scope
    : scopes[0] ?? ''

  const scopedRows = scopeField
    ? rows.filter(
        row => row[scopeField] === selectedScope,
      )
    : rows

  const models = unique(
    scopedRows.map(row => row.model),
  )

  const metrics = unique(
    scopedRows.flatMap(row =>
      Object.keys(row).filter(
        key =>
          key !== 'interval' &&
          typeof row[key] === 'number' &&
          Number.isFinite(row[key]),
      ),
    ),
  )

  const selectedMetric = metrics.includes(metric)
    ? metric
    : metrics[0] ?? ''

  const firstModel = models.includes(modelA)
    ? modelA
    : models[0] ?? ''

  const secondModel =
    models.includes(modelB) && modelB !== firstModel
      ? modelB
      : models.find(model => model !== firstModel) ?? ''

  const selectedModels =
    mode === 'single'
      ? [firstModel]
      : mode === 'compare'
        ? [firstModel, secondModel].filter(Boolean)
        : models

  const visibleRows = scopedRows.filter(
    row => selectedModels.includes(row.model),
  )

  const unit = metricUnit(reportId, selectedMetric)


  // ==================================================
  // CHART DATA
  // ==================================================

  const isTimeline = reportId === 'half_hour_performance'

  const isBenchmark = reportId === 'inference_benchmark'

  const grouped = isTimeline || isBenchmark

  const groupField = isTimeline ? 'time' : 'device'

  const chartData: ChartPoint[] = []

  const series = selectedModels.map((model, index) => ({
    model,
    dataKey: `series_${index}`,
    colour: modelColour(model),
  }))

  if (grouped) {

    const groups = unique(
      visibleRows
        .map(row => row[groupField])
        .filter(
          (value): value is string =>
            typeof value === 'string',
        ),
    ).sort()

    for (const group of groups) {

      const point: ChartPoint = {
        label: group,
      }

      for (const item of series) {

        const row = visibleRows.find(
          value =>
            value.model === item.model &&
            value[groupField] === group,
        )

        const value = row?.[selectedMetric]

        if (
          typeof value === 'number' &&
          Number.isFinite(value)
        ) {
          point[item.dataKey] = displayValue(
            reportId,
            selectedMetric,
            value,
          )
        }
      }

      chartData.push(point)
    }

  } else {

    for (const row of visibleRows) {

      const value = row[selectedMetric]

      if (
        typeof value === 'number' &&
        Number.isFinite(value)
      ) {
        chartData.push({
          label: row.model,
          value: displayValue(
            reportId,
            selectedMetric,
            value,
          ),
        })
      }
    }
  }


  // ==================================================
  // PAGE
  // ==================================================

  return (

    <Stack spacing={3}>

      <Box>
        <Typography variant="h4">
          Model Analytics
        </Typography>

        <Typography
          color="text.secondary"
          sx={{ mt: 1 }}
        >
          Explore recorded model evaluation results and
          compare forecasting and classification
          performance.
        </Typography>
      </Box>

      {catalogueError && (
        <Alert severity="error">
          {catalogueError}
        </Alert>
      )}

      {!catalogue && !catalogueError && (
        <Box sx={{ textAlign: 'center', py: 5 }}>
          <CircularProgress />
        </Box>
      )}

      {catalogue && (

        <Paper sx={{ p: 3, borderRadius: 3 }}>

          <Stack spacing={2.5}>

            <Typography variant="h6">
              Evaluation report
            </Typography>

            <TextField
              select
              fullWidth
              label="Select report"
              value={reportId}
              onChange={event =>
                changeReport(event.target.value)
              }
            >
              {catalogue.reports.map(report => (

                <MenuItem
                  key={report.report_id}
                  value={report.report_id}
                  disabled={!report.available}
                >
                  {report.title}
                  {!report.available && ' (Unavailable)'}
                </MenuItem>

              ))}
            </TextField>

            <Typography
              variant="caption"
              color="text.secondary"
            >
              {catalogue.number_of_available_reports}
              {' of '}
              {catalogue.number_of_reports}
              {' evaluation reports available'}
            </Typography>

            {catalogue.number_of_available_reports === 0 && (
              <Alert severity="warning">
                No evaluation reports are available.
              </Alert>
            )}

            {detail && (

              <Box
                sx={{
                  display: 'grid',
                  gridTemplateColumns: {
                    xs: '1fr',
                    md: 'repeat(2, 1fr)',
                  },
                  gap: 2,
                }}
              >

                {scopes.length > 0 && (

                  <TextField
                    select
                    fullWidth
                    label={scopeLabel}
                    value={selectedScope}
                    onChange={event => {
                      setScope(event.target.value)
                      setMetric('')
                    }}
                  >
                    {scopes.map(value => (
                      <MenuItem key={value} value={value}>
                        {value === 'Std'
                          ? 'Standard'
                          : value === 'ToU'
                            ? 'Time of Use'
                            : value}
                      </MenuItem>
                    ))}
                  </TextField>

                )}

                <TextField
                  select
                  fullWidth
                  label="Performance metric"
                  value={selectedMetric}
                  onChange={event =>
                    setMetric(event.target.value)
                  }
                >
                  {metrics.map(value => (
                    <MenuItem key={value} value={value}>
                      {metricLabel(value)}
                    </MenuItem>
                  ))}
                </TextField>

                <TextField
                  select
                  fullWidth
                  label="Comparison mode"
                  value={mode}
                  onChange={event =>
                    setMode(
                      event.target.value as ComparisonMode,
                    )
                  }
                >
                  <MenuItem value="all">
                    All models
                  </MenuItem>

                  <MenuItem value="single">
                    Individual model
                  </MenuItem>

                  <MenuItem
                    value="compare"
                    disabled={models.length < 2}
                  >
                    Compare two models
                  </MenuItem>
                </TextField>

                {mode !== 'all' && (

                  <TextField
                    select
                    fullWidth
                    label="Model"
                    value={firstModel}
                    onChange={event =>
                      setModelA(event.target.value)
                    }
                  >
                    {models.map(model => (
                      <MenuItem key={model} value={model}>
                        {model}
                      </MenuItem>
                    ))}
                  </TextField>

                )}

                {mode === 'compare' && (

                  <TextField
                    select
                    fullWidth
                    label="Compare with"
                    value={secondModel}
                    onChange={event =>
                      setModelB(event.target.value)
                    }
                  >
                    {models
                      .filter(model => model !== firstModel)
                      .map(model => (
                        <MenuItem key={model} value={model}>
                          {model}
                        </MenuItem>
                      ))}
                  </TextField>

                )}

              </Box>

            )}

          </Stack>

        </Paper>

      )}

      {reportError && (
        <Alert severity="error">{reportError}</Alert>
      )}

      {reportId && !detail && !reportError && (
        <Box sx={{ textAlign: 'center', py: 5 }}>
          <CircularProgress />
        </Box>
      )}

      {detail && chartData.length === 0 && (
        <Alert severity="warning">
          No numerical results are available for this
          selection.
        </Alert>
      )}

      {detail && chartData.length > 0 && (

        <Paper sx={{ p: 3, borderRadius: 3 }}>

          <Typography variant="h6">
            {detail.title}
          </Typography>

          <Typography
            color="text.secondary"
            sx={{ mb: 3 }}
          >
            {metricLabel(selectedMetric)} ({unit})
          </Typography>

          {isBenchmark && (
            <Alert severity="info" sx={{ mb: 3 }}>
              These are local inference benchmark results
              recorded on the development machine, not
              Azure endpoint response times.
              Missing model/device combinations were not
              benchmarked.
            </Alert>
          )}

          <Box sx={{ height: 380, minWidth: 0 }}>

            <ResponsiveContainer width="100%" height="100%">

              {isTimeline ? (

                <LineChart data={chartData}>

                  <CartesianGrid
                    strokeDasharray="3 3"
                    vertical={false}
                  />

                  <XAxis
                    dataKey="label"
                    minTickGap={30}
                  />

                  <YAxis
                    width={75}
                    tickFormatter={formatValue}
                  />

                  <Tooltip
                    formatter={value =>
                      typeof value === 'number'
                        ? `${formatValue(value)} ${unit}`
                        : String(value ?? '')
                    }
                  />

                  <Legend />

                  {selectedMetric.includes('bias') && (
                    <ReferenceLine y={0} stroke="#64748B" />
                  )}

                  {series.map(item => (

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

                  <CartesianGrid
                    strokeDasharray="3 3"
                    vertical={false}
                  />

                  <XAxis
                    dataKey="label"
                    interval={0}
                  />

                  <YAxis
                    width={75}
                    tickFormatter={formatValue}
                  />

                  <Tooltip
                    formatter={value =>
                      typeof value === 'number'
                        ? `${formatValue(value)} ${unit}`
                        : String(value ?? '')
                    }
                  />

                  {selectedMetric.includes('bias') && (
                    <ReferenceLine y={0} stroke="#64748B" />
                  )}

                  {grouped ? (

                    <>
                      <Legend />

                      {series.map(item => (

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

                    <Bar
                      dataKey="value"
                      name={metricLabel(selectedMetric)}
                      radius={[4, 4, 0, 0]}
                      maxBarSize={100}
                    >
                      {chartData.map(point => (

                        <Cell
                          key={point.label}
                          fill={modelColour(point.label)}
                        />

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

        <Paper sx={{ p: 3, borderRadius: 3 }}>

          <Typography variant="h6" sx={{ mb: 2 }}>
            Numerical results
          </Typography>

          <TableContainer sx={{ maxHeight: 420 }}>

            <Table stickyHeader size="small">

              <TableHead>

                <TableRow>

                  <TableCell>Model</TableCell>

                  {grouped && (
                    <TableCell>
                      {isTimeline ? 'Time' : 'Device'}
                    </TableCell>
                  )}

                  <TableCell align="right">
                    {metricLabel(selectedMetric)} ({unit})
                  </TableCell>

                </TableRow>

              </TableHead>

              <TableBody>

                {visibleRows.map((row, index) => {

                  const value = row[selectedMetric]

                  return (

                    <TableRow
                      key={`${row.model}-${index}`}
                      hover
                    >

                      <TableCell>
                        {row.model}
                      </TableCell>

                      {grouped && (
                        <TableCell>
                          {String(row[groupField] ?? '')}
                        </TableCell>
                      )}

                      <TableCell align="right">
                        {typeof value === 'number'
                          ? formatValue(
                              displayValue(
                                reportId,
                                selectedMetric,
                                value,
                              ),
                            )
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