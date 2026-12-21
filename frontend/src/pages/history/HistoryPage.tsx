import { useEffect, useState } from 'react'

import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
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
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { historyApi } from '../../api/history'
import type {
  HistoryKind,
  HistoryEntry,
  HistoryList,
  HistoryDetail,
} from '../../api/history'

import { getErrorMessage } from '../../api/client'

import {
  MODEL_LABELS,
  MODEL_COLOURS,
} from '../../types/energy'

import type {
  HouseholdForecast,
} from '../../types/energy'

import RecommendationResult from
  '../../components/energy/RecommendationResult'


const PAGE_SIZE = 20


function ForecastHistoryResult({
  result,
}: {
  result: HouseholdForecast
}) {

  const models = (
    ['baseline', 'random_forest', 'cnn'] as const
  ).filter(model => Boolean(result.forecasts[model]))

  const chartData = Array.from(
    { length: 48 },
    (_, interval) => {

      const hours = String(
        Math.floor(interval / 2),
      ).padStart(2, '0')

      const minutes = interval % 2 === 0
        ? '00'
        : '30'

      const row: Record<string, string | number> = {
        time: `${hours}:${minutes}`,
      }

      for (const model of models) {

        const value =
          result.forecasts[model]?.predictions[interval]

        if (typeof value === 'number') {
          row[model] = value
        }
      }

      return row
    },
  )

  return (

    <Stack spacing={3}>

      <Box
        sx={{
          display: 'grid',
          gridTemplateColumns: {
            xs: '1fr',
            md: 'repeat(3, 1fr)',
          },
          gap: 2,
        }}
      >

        {models.map(model => (

          <Paper
            key={model}
            variant="outlined"
            sx={{ p: 2 }}
          >

            <Typography color="text.secondary">
              {MODEL_LABELS[model]}
            </Typography>

            <Typography variant="h5" sx={{ mt: 1 }}>
              {result.forecasts[model]?.summary
                .total_consumption_kwh.toFixed(2)} kWh
            </Typography>

            <Typography variant="caption">
              Predicted daily consumption
            </Typography>

          </Paper>

        ))}

      </Box>

      <Box sx={{ height: 350, minWidth: 0 }}>

        <ResponsiveContainer width="100%" height="100%">

          <LineChart data={chartData}>

            <CartesianGrid
              strokeDasharray="3 3"
              vertical={false}
            />

            <XAxis dataKey="time" minTickGap={30} />

            <YAxis />

            <Tooltip
              formatter={value =>
                typeof value === 'number'
                  ? `${value.toFixed(3)} kWh`
                  : String(value ?? '')
              }
            />

            <Legend />

            {models.map(model => (

              <Line
                key={model}
                dataKey={model}
                name={MODEL_LABELS[model]}
                stroke={MODEL_COLOURS[model]}
                strokeWidth={2.5}
                type="linear"
                dot={false}
              />

            ))}

          </LineChart>

        </ResponsiveContainer>

      </Box>

    </Stack>

  )
}


export default function HistoryPage() {

  const [kind, setKind] = useState<HistoryKind | ''>('')

  const [offset, setOffset] = useState(0)
  const [refresh, setRefresh] = useState(0)

  const [list, setList] = useState<HistoryList | null>(null)

  const [selectedId, setSelectedId] =
    useState<number | null>(null)

  const [detail, setDetail] =
    useState<HistoryDetail | null>(null)

  const [error, setError] = useState('')
  const [detailError, setDetailError] = useState('')

  const [deleteTarget, setDeleteTarget] =
    useState<HistoryEntry | null>(null)

  const [deleting, setDeleting] = useState(false)

  const [message, setMessage] = useState('')


  useEffect(() => {

    const controller = new AbortController()

    historyApi
      .getHistory(kind, PAGE_SIZE, offset, controller.signal)
      .then(result => {

        if (!controller.signal.aborted) {
          setList(result)
        }
      })
      .catch(error => {

        if (!controller.signal.aborted) {
          setError(getErrorMessage(error))
        }
      })

    return () => controller.abort()

  }, [kind, offset, refresh])


  useEffect(() => {

    if (selectedId === null) return

    const controller = new AbortController()

    historyApi
      .getDetail(selectedId, controller.signal)
      .then(result => {

        if (!controller.signal.aborted) {
          setDetail(result)
        }
      })
      .catch(error => {

        if (!controller.signal.aborted) {
          setDetailError(getErrorMessage(error))
        }
      })

    return () => controller.abort()

  }, [selectedId])


  function changeFilter(value: HistoryKind | '') {

    if (value === kind) return

    setKind(value)
    setOffset(0)
    setList(null)
    setSelectedId(null)
    setDetail(null)
    setError('')
    setDetailError('')
  }


  function changePage(value: number) {

    setOffset(value)
    setList(null)
    setError('')
  }


  function viewEntry(id: number) {

    if (selectedId === id) return

    setSelectedId(id)
    setDetail(null)
    setDetailError('')
  }


  async function confirmDelete() {

    if (!deleteTarget) return

    setDeleting(true)
    setError('')
    setMessage('')

    try {

      await historyApi.deleteEntry(deleteTarget.id)

      if (selectedId === deleteTarget.id) {
        setSelectedId(null)
        setDetail(null)
        setDetailError('')
      }

      if (list?.history.length === 1 && offset > 0) {
        setOffset(Math.max(0, offset - PAGE_SIZE))
      }

      setList(null)
      setRefresh(value => value + 1)

      setDeleteTarget(null)
      setMessage('History entry deleted successfully.')

    } catch (error) {

      setError(getErrorMessage(error))
      setDeleteTarget(null)

    } finally {

      setDeleting(false)
    }
  }


  return (

    <Stack spacing={3}>

      <Box>

        <Typography variant="h4">
          My History
        </Typography>

        <Typography
          color="text.secondary"
          sx={{ mt: 1 }}
        >
          Review your previously saved forecasts and
          energy recommendations.
        </Typography>

      </Box>

      {error && (
        <Alert severity="error">{error}</Alert>
      )}

      {message && (
        <Alert severity="success">{message}</Alert>
      )}

      <Paper sx={{ p: 3, borderRadius: 3 }}>

        <Stack spacing={2}>

          <TextField
            select
            label="Activity type"
            value={kind}
            disabled={deleting}
            onChange={event =>
              changeFilter(
                event.target.value as HistoryKind | '',
              )
            }
            sx={{ maxWidth: 320 }}
          >

            <MenuItem value="">
              All activities
            </MenuItem>

            <MenuItem value="forecast">
              Forecasts
            </MenuItem>

            <MenuItem value="recommendation">
              Recommendations
            </MenuItem>

          </TextField>

          {!list && !error && (
            <Box sx={{ textAlign: 'center', py: 4 }}>
              <CircularProgress />
            </Box>
          )}

          {list && list.total === 0 && (

            <Alert severity="info">
              No saved results yet. Save a forecast or
              recommendation to view it here.
            </Alert>

          )}

          {list && list.history.length > 0 && (

            <TableContainer>

              <Table size="small">

                <TableHead>

                  <TableRow>
                    <TableCell>Activity</TableCell>
                    <TableCell>Household</TableCell>
                    <TableCell>Forecast date</TableCell>
                    <TableCell>Model</TableCell>
                    <TableCell>Saved at</TableCell>
                    <TableCell>Actions</TableCell>
                  </TableRow>

                </TableHead>

                <TableBody>

                  {list.history.map(entry => (

                    <TableRow key={entry.id} hover>

                      <TableCell>
                        <Chip
                          size="small"
                          label={entry.kind}
                          color={
                            entry.kind === 'forecast'
                              ? 'primary'
                              : 'default'
                          }
                        />
                      </TableCell>

                      <TableCell>
                        {entry.household_id}
                      </TableCell>

                      <TableCell>
                        {entry.forecast_date}
                      </TableCell>

                      <TableCell>
                        {MODEL_LABELS[entry.model]}
                      </TableCell>

                      <TableCell>
                        {new Date(entry.created_at)
                          .toLocaleString('en-GB')}
                      </TableCell>

                      <TableCell>

                        <Stack direction="row" spacing={1}>

                          <Button
                            size="small"
                            disabled={deleting}
                            onClick={() =>
                              viewEntry(entry.id)
                            }
                          >
                            View
                          </Button>

                          <Button
                            size="small"
                            color="error"
                            disabled={deleting}
                            onClick={() =>
                              setDeleteTarget(entry)
                            }
                          >
                            Delete
                          </Button>

                        </Stack>

                      </TableCell>

                    </TableRow>

                  ))}

                </TableBody>

              </Table>

            </TableContainer>

          )}

          {list && list.total > 0 && (

            <Stack
              direction="row"
              sx={{
                justifyContent: 'space-between',
                alignItems: 'center',
              }}
            >

              <Typography variant="body2">
                {offset + 1}–
                {Math.min(offset + PAGE_SIZE, list.total)}
                {' of '}
                {list.total}
              </Typography>

              <Stack direction="row" spacing={1}>

                <Button
                  disabled={offset === 0 || deleting}
                  onClick={() =>
                    changePage(
                      Math.max(0, offset - PAGE_SIZE),
                    )
                  }
                >
                  Previous
                </Button>

                <Button
                  disabled={
                    offset + PAGE_SIZE >= list.total ||
                    deleting
                  }
                  onClick={() =>
                    changePage(offset + PAGE_SIZE)
                  }
                >
                  Next
                </Button>

              </Stack>

            </Stack>

          )}

        </Stack>

      </Paper>

      {detailError && (
        <Alert severity="error">{detailError}</Alert>
      )}

      {selectedId !== null && !detail && !detailError && (
        <Box sx={{ textAlign: 'center', py: 4 }}>
          <CircularProgress />
        </Box>
      )}

      {detail && (

        <Paper sx={{ p: 3, borderRadius: 3 }}>

          <Stack spacing={3}>

            <Stack
              direction="row"
              sx={{
                justifyContent: 'space-between',
                alignItems: 'center',
              }}
            >

              <Typography variant="h6">
                Saved {detail.kind}
              </Typography>

              <Button
                onClick={() => {
                  setSelectedId(null)
                  setDetail(null)
                  setDetailError('')
                }}
              >
                Close
              </Button>

            </Stack>

            <Typography color="text.secondary">
              {detail.household_id} · {detail.forecast_date}
              {' · '}
              {detail.dataset_split}
            </Typography>

            {detail.kind === 'forecast' ? (

              <ForecastHistoryResult result={detail.result} />

            ) : (

              <RecommendationResult result={detail.result} />

            )}

          </Stack>

        </Paper>

      )}

      <Dialog
        open={deleteTarget !== null}
        onClose={() => {
          if (!deleting) setDeleteTarget(null)
        }}
      >

        <DialogTitle>
          Delete saved result?
        </DialogTitle>

        <DialogContent>

          <Typography>
            This will permanently delete the selected
            history record from your account.
          </Typography>

        </DialogContent>

        <DialogActions>

          <Button
            disabled={deleting}
            onClick={() => setDeleteTarget(null)}
          >
            Cancel
          </Button>

          <Button
            disabled={deleting}
            color="error"
            variant="contained"
            onClick={confirmDelete}
          >
            {deleting ? 'Deleting...' : 'Delete'}
          </Button>

        </DialogActions>

      </Dialog>

    </Stack>
  )
}