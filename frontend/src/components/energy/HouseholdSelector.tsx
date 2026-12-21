import {
  Alert,
  Box,
  Button,
  LinearProgress,
  MenuItem,
  Stack,
  TextField,
} from '@mui/material'

import type { useHouseholdSelection } from '../../hooks/useHouseholdSelection'
import type { DatasetSplit } from '../../types/energy'


interface HouseholdSelectorProps {
  selection: ReturnType<typeof useHouseholdSelection>
  disabled?: boolean
  onChange?: () => void
}


export default function HouseholdSelector({
  selection,
  disabled = false,
  onChange,
}: HouseholdSelectorProps) {

  return (
    <Stack spacing={2}>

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

        <TextField
          select
          label="Dataset"
          value={selection.split}
          disabled={disabled}
          onChange={event => {
            onChange?.()

            selection.changeSplit(
              event.target.value as DatasetSplit
            )
          }}
          fullWidth
        >
          <MenuItem value="train">Training</MenuItem>

          <MenuItem value="validation">
            Validation
          </MenuItem>

          <MenuItem value="test">Test</MenuItem>
        </TextField>

        <TextField
          select
          label="Household"
          value={selection.householdId}
          disabled={
            disabled ||
            !selection.households?.length
          }
          onChange={event => {
            onChange?.()
            selection.changeHousehold(event.target.value)
          }}
          helperText={
            `${selection.households?.length ?? 0} available households`
          }
          fullWidth
        >

          <MenuItem value="">
            Select household
          </MenuItem>

          {selection.households?.map(household => (
            <MenuItem
              key={household.household_id}
              value={household.household_id}
            >
              {household.household_id}
            </MenuItem>
          ))}

        </TextField>

        <TextField
          select
          label="Forecast date"
          value={selection.forecastDate}
          disabled={
            disabled ||
            !selection.dates?.length
          }
          onChange={event => {
            onChange?.()
            selection.changeDate(event.target.value)
          }}
          helperText={
            `${selection.dates?.length ?? 0} available dates`
          }
          fullWidth
        >

          <MenuItem value="">
            Select date
          </MenuItem>

          {selection.dates?.map(date => (
            <MenuItem key={date} value={date}>
              {date}
            </MenuItem>
          ))}

        </TextField>

      </Box>

      {selection.loading && <LinearProgress />}

      {selection.error && (
        <Alert
          severity="error"
          action={
            <Button
              color="inherit"
              size="small"
              onClick={() => {
                onChange?.()
                selection.retry()
              }}
            >
              Retry
            </Button>
          }
        >
          {selection.error}
        </Alert>
      )}

      {selection.households?.length === 0 && (
        <Alert severity="info">
          No households are available in this dataset.
        </Alert>
      )}

      {selection.dates?.length === 0 && (
        <Alert severity="info">
          No forecast dates are available for this household.
        </Alert>
      )}

    </Stack>
  )
}