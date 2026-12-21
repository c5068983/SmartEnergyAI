import { useState } from 'react'

import {
  Alert,
  Box,
  Button,
  LinearProgress,
  Paper,
  Stack,
  Typography,
} from '@mui/material'

import LocalLaundryServiceRoundedIcon from '@mui/icons-material/LocalLaundryServiceRounded'

import HouseholdSelector from '../../components/energy/HouseholdSelector'
import ApplianceFields from '../../components/energy/ApplianceFields'
import ApplianceResult from '../../components/energy/ApplianceResult'

import { useHouseholdSelection } from '../../hooks/useHouseholdSelection'

import { energyApi } from '../../api/energy'
import { getErrorMessage } from '../../api/client'

import {
  DEFAULT_APPLIANCE,
  validateAppliance,
} from '../../utils/appliance'

import type {
  ApplianceDraft,
  ApplianceOptimisation,
} from '../../types/energy'


export default function AppliancePage() {

  // ==================================================
  // 1. COMPONENT STATE
  // ==================================================

  const selection = useHouseholdSelection()

  const [appliance, setAppliance] =
    useState<ApplianceDraft>({
      ...DEFAULT_APPLIANCE,
    })

  const [result, setResult] =
    useState<ApplianceOptimisation | null>(null)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')


  // ==================================================
  // 2. OPTIMISE APPLIANCE
  // ==================================================

  function clearResult() {
    setResult(null)
    setError('')
  }

  async function optimiseAppliance() {
    if (
      !selection.householdId ||
      !selection.forecastDate
    ) {
      return
    }

    clearResult()
    setLoading(true)

    try {
      const parameters = validateAppliance(appliance)

      const response =
        await energyApi.optimiseAppliance(
          selection.householdId,
          {
            forecast_date: selection.forecastDate,
            split: selection.split,
            appliance: parameters,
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
  // 3. APPLIANCE OPTIMISATION INTERFACE
  // ==================================================

  return (
    <Stack spacing={3}>

      <Box>
        <Typography variant="h4">
          Appliance Optimisation
        </Typography>

        <Typography
          color="text.secondary"
          sx={{ mt: 1 }}
        >
          Identify cheaper operating periods for flexible
          household appliances within your permitted hours.
        </Typography>
      </Box>


      {/* Household selection */}

      <Paper sx={{ p: 3 }}>
        <Stack spacing={3}>

          <Typography variant="h6">
            Household and date
          </Typography>

          <HouseholdSelector
            selection={selection}
            disabled={loading}
            onChange={clearResult}
          />

        </Stack>
      </Paper>


      {/* Appliance requirements */}

      <Paper sx={{ p: 3 }}>
        <Stack spacing={3}>

          <Typography variant="h6">
            Appliance requirements
          </Typography>

          <ApplianceFields
            value={appliance}
            disabled={loading}
            onChange={value => {
              clearResult()
              setAppliance(value)
            }}
          />

          <Box>
            <Button
              variant="contained"
              size="large"
              startIcon={<LocalLaundryServiceRoundedIcon />}
              disabled={
                loading ||
                selection.loading ||
                Boolean(selection.error) ||
                !selection.householdId ||
                !selection.forecastDate
              }
              onClick={() => void optimiseAppliance()}
            >
              {loading
                ? 'Optimising...'
                : 'Find cheapest schedule'}
            </Button>
          </Box>

          {loading && <LinearProgress />}

        </Stack>
      </Paper>


      {/* Validation and service errors */}

      {error && (
        <Alert severity="error">
          {error}
        </Alert>
      )}


      {/* Optimisation results */}

      {result && (
        <ApplianceResult result={result} />
      )}

    </Stack>
  )
}