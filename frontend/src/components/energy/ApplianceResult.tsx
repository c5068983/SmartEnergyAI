import {
  Alert,
  Box,
  Chip,
  Paper,
  Stack,
  Typography,
} from '@mui/material'

import type { ApplianceOptimisation } from '../../types/energy'


interface ApplianceResultProps {
  result: ApplianceOptimisation
}


export default function ApplianceResult({
  result,
}: ApplianceResultProps) {

  const schedules = [
    {
      label: 'Original schedule',
      schedule: result.original_schedule,
      colour: '#64748B',
    },
    {
      label: 'Optimised schedule',
      schedule: result.optimised_schedule,
      colour: '#087F5B',
    },
  ]

  return (
    <Stack spacing={3}>

      {/* Optimisation outcome */}

      <Alert
        severity={
          result.feasible_alternative_schedule
            ? 'success'
            : 'info'
        }
      >
        {result.feasible_alternative_schedule
          ? 'A cheaper feasible operating schedule was identified.'
          : 'No cheaper alternative was found within the permitted operating hours.'}
      </Alert>


      {/* Appliance information */}

      <Box
        sx={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: 1,
        }}
      >
        <Chip label={result.appliance_name} />

        <Chip label={`${result.energy_kwh} kWh per cycle`} />

        <Chip label={`${result.duration_minutes} minutes`} />

        <Chip
          label={
            result.tariff_type === 'Std'
              ? 'Standard tariff'
              : 'Time-of-Use tariff'
          }
        />
      </Box>


      {/* Schedule and savings cards */}

      <Box
        sx={{
          display: 'grid',
          gridTemplateColumns: {
            xs: '1fr',
            md: 'repeat(3, minmax(0, 1fr))',
          },
          gap: 2,
        }}
      >

        {schedules.map(item => (
          <Paper
            key={item.label}
            sx={{
              p: 3,
              borderTop: `4px solid ${item.colour}`,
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
              {item.schedule.start_time}
              {' – '}
              {item.schedule.end_time}
            </Typography>

            <Typography sx={{ mt: 1 }}>
              Estimated cost
            </Typography>

            <Typography
              variant="h5"
              sx={{ fontWeight: 600 }}
            >
              £{item.schedule.cost_gbp.toFixed(4)}
            </Typography>
          </Paper>
        ))}

        <Paper
          sx={{
            p: 3,
            borderTop: '4px solid #087F5B',
          }}
        >
          <Typography color="text.secondary">
            Estimated saving per cycle
          </Typography>

          <Typography
            variant="h4"
            sx={{
              color: 'success.main',
              fontWeight: 700,
              mt: 1,
            }}
          >
            £{result.potential_saving_gbp.toFixed(4)}
          </Typography>

          <Typography sx={{ mt: 1 }}>
            {result.potential_saving_percent.toFixed(2)}%
            potential cost reduction
          </Typography>
        </Paper>

      </Box>


      {/* Schedule comparison timeline */}

      <Paper sx={{ p: 3 }}>

        <Stack spacing={3}>

          <Typography variant="h6">
            Operating schedule comparison
          </Typography>

          {schedules.map(item => (
            <Box key={item.label}>

              <Typography
                variant="body2"
                sx={{ mb: 1 }}
              >
                {item.label}: {item.schedule.start_time}
                {' – '}
                {item.schedule.end_time} GMT
              </Typography>

              <Box
                sx={{
                  height: 32,
                  bgcolor: 'action.hover',
                  borderRadius: 1,
                  position: 'relative',
                  overflow: 'hidden',
                }}
              >
                <Box
                  sx={{
                    position: 'absolute',
                    top: 0,
                    bottom: 0,
                    left:
                      `${item.schedule.start_interval / 48 * 100}%`,
                    width:
                      `${(
                        item.schedule.end_interval -
                        item.schedule.start_interval
                      ) / 48 * 100}%`,
                    bgcolor: item.colour,
                    borderRadius: 1,
                  }}
                />
              </Box>

            </Box>
          ))}

          <Box
            sx={{
              display: 'flex',
              justifyContent: 'space-between',
            }}
          >
            {[
              '00:00',
              '06:00',
              '12:00',
              '18:00',
              '24:00',
            ].map(time => (
              <Typography
                key={time}
                variant="caption"
                color="text.secondary"
              >
                {time}
              </Typography>
            ))}
          </Box>

          <Typography variant="body2">
            Permitted hours:{' '}
            {result.permitted_operating_hours.earliest_start}
            {' – '}
            {result.permitted_operating_hours.latest_finish}
            {' GMT'}
          </Typography>

          <Typography variant="body2">
            Feasible schedules evaluated:{' '}
            <strong>
              {result.evaluated_schedules}
            </strong>
          </Typography>

          <Typography
            variant="caption"
            color="text.secondary"
          >
            Assumption: {result.assumption}
          </Typography>

        </Stack>

      </Paper>

      <Alert severity="info">
        This is a cost-based scheduling suggestion only.
        Operate appliances according to manufacturer
        instructions and only during suitable, safe hours.
        No appliance is controlled automatically.
      </Alert>

    </Stack>
  )
}