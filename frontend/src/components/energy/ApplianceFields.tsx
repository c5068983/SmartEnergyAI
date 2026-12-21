import {
  Box,
  MenuItem,
  TextField,
} from '@mui/material'

import type { ApplianceDraft } from '../../types/energy'

import { intervalToTime } from '../../utils/appliance'


interface ApplianceFieldsProps {
  value: ApplianceDraft
  onChange: (value: ApplianceDraft) => void
  disabled?: boolean
}


const START_INTERVALS = Array.from(
  { length: 48 },
  (_, index) => index
)

const END_INTERVALS = Array.from(
  { length: 48 },
  (_, index) => index + 1
)


export default function ApplianceFields({
  value,
  onChange,
  disabled = false,
}: ApplianceFieldsProps) {

  function update<K extends keyof ApplianceDraft>(
    key: K,
    fieldValue: ApplianceDraft[K]
  ) {
    onChange({
      ...value,
      [key]: fieldValue,
    })
  }

  return (
    <Box
      sx={{
        display: 'grid',
        gridTemplateColumns: {
          xs: '1fr',
          sm: 'repeat(2, minmax(0, 1fr))',
          lg: 'repeat(3, minmax(0, 1fr))',
        },
        gap: 2,
      }}
    >

      <TextField
        label="Appliance name"
        value={value.appliance_name}
        onChange={event =>
          update('appliance_name', event.target.value)
        }
        disabled={disabled}
        required
        fullWidth
      />

      <TextField
        label="Energy per cycle (kWh)"
        type="number"
        value={value.energy_kwh}
        onChange={event =>
          update('energy_kwh', event.target.value)
        }
        helperText="Use the appliance's estimated cycle energy."
        disabled={disabled}
        required
        fullWidth
      />

      <TextField
        select
        label="Cycle duration"
        value={value.duration_intervals}
        onChange={event =>
          update(
            'duration_intervals',
            Number(event.target.value)
          )
        }
        disabled={disabled}
        fullWidth
      >
        {END_INTERVALS.map(interval => (
          <MenuItem key={interval} value={interval}>
            {interval * 30} minutes
          </MenuItem>
        ))}
      </TextField>

      <TextField
        select
        label="Original start time (GMT)"
        value={value.original_start}
        onChange={event =>
          update(
            'original_start',
            Number(event.target.value)
          )
        }
        disabled={disabled}
        fullWidth
      >
        {START_INTERVALS.map(interval => (
          <MenuItem key={interval} value={interval}>
            {intervalToTime(interval)}
          </MenuItem>
        ))}
      </TextField>

      <TextField
        select
        label="Earliest permitted start (GMT)"
        value={value.earliest_start}
        onChange={event =>
          update(
            'earliest_start',
            Number(event.target.value)
          )
        }
        disabled={disabled}
        fullWidth
      >
        {START_INTERVALS.map(interval => (
          <MenuItem key={interval} value={interval}>
            {intervalToTime(interval)}
          </MenuItem>
        ))}
      </TextField>

      <TextField
        select
        label="Latest permitted finish (GMT)"
        value={value.latest_finish}
        onChange={event =>
          update(
            'latest_finish',
            Number(event.target.value)
          )
        }
        disabled={disabled}
        fullWidth
      >
        {END_INTERVALS.map(interval => (
          <MenuItem key={interval} value={interval}>
            {intervalToTime(interval)}
          </MenuItem>
        ))}
      </TextField>

    </Box>
  )
}