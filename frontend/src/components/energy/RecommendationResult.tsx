import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  AlertTitle,
  Box,
  Chip,
  Paper,
  Stack,
  Typography,
} from '@mui/material'

import ExpandMoreRoundedIcon from '@mui/icons-material/ExpandMoreRounded'

import ApplianceResult from './ApplianceResult'

import { MODEL_LABELS } from '../../types/energy'

import type {
  RecommendationResponse,
} from '../../types/energy'


interface RecommendationResultProps {
  result: RecommendationResponse
}


export default function RecommendationResult({
  result,
}: RecommendationResultProps) {

  const classification =
    result.evidence.classification

  return (
    <Stack spacing={3}>

      {/* Forecast and tariff information */}

      <Box
        sx={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: 1,
        }}
      >
        <Chip label={result.household_id} />
        <Chip label={result.forecast_date} />

        <Chip
          color="primary"
          label={MODEL_LABELS[result.model]}
        />

        <Chip
          label={
            result.tariff_type === 'Std'
              ? 'Standard tariff'
              : 'Time-of-Use tariff'
          }
        />
      </Box>


      {/* Energy and budget summary */}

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

        <Paper sx={{ p: 3 }}>
          <Typography color="text.secondary">
            Predicted daily consumption
          </Typography>

          <Typography
            variant="h4"
            sx={{ mt: 1, fontWeight: 700 }}
          >
            {result.predicted_daily_consumption_kwh.toFixed(3)} kWh
          </Typography>
        </Paper>

        <Paper sx={{ p: 3 }}>
          <Typography color="text.secondary">
            Estimated daily electricity cost
          </Typography>

          <Typography
            variant="h4"
            sx={{ mt: 1, fontWeight: 700 }}
          >
            £{result.predicted_daily_cost_gbp.toFixed(4)}
          </Typography>
        </Paper>

        <Paper sx={{ p: 3 }}>
          <Typography color="text.secondary">
            Daily energy budget
          </Typography>

          <Typography
            variant="h4"
            sx={{ mt: 1, fontWeight: 700 }}
          >
            {result.daily_budget_gbp === null
              ? 'Not set'
              : `£${result.daily_budget_gbp.toFixed(2)}`}
          </Typography>
        </Paper>

      </Box>


      {/* Classification agreement evidence */}

      {result.classification_enabled && classification && (
        <Paper sx={{ p: 3 }}>
          <Stack spacing={2}>

            <Typography variant="h6">
              Classification and model agreement
            </Typography>

            <Box
              sx={{
                display: 'grid',
                gridTemplateColumns: {
                  xs: '1fr',
                  sm: 'repeat(2, minmax(0, 1fr))',
                  lg: 'repeat(4, minmax(0, 1fr))',
                },
                gap: 2,
              }}
            >
              {[
                {
                  label: 'HIGH consumption during HIGH tariff',
                  value:
                    classification.classification_high_tariff_intervals,
                },
                {
                  label: 'Agreed HIGH intervals',
                  value:
                    classification.high_agreement_intervals,
                },
                {
                  label: 'HIGH disagreement intervals',
                  value:
                    classification.high_disagreement_intervals,
                },
                {
                  label: 'Overall category agreement',
                  value:
                    `${classification.model_agreement_percent.toFixed(2)}%`,
                },
              ].map(item => (
                <Box key={item.label}>
                  <Typography
                    variant="body2"
                    color="text.secondary"
                  >
                    {item.label}
                  </Typography>

                  <Typography
                    variant="h5"
                    sx={{ fontWeight: 700, mt: 0.5 }}
                  >
                    {item.value}
                  </Typography>
                </Box>
              ))}
            </Box>

            <Typography
              variant="caption"
              color="text.secondary"
            >
              Model agreement is not measured accuracy
              or a probability of correctness.
            </Typography>

          </Stack>
        </Paper>
      )}


      {/* Recommendations */}

      <Paper sx={{ p: 3 }}>
        <Stack spacing={2}>

          <Typography variant="h6">
            Energy recommendations
            {' '}
            ({result.number_of_recommendations})
          </Typography>

          {result.recommendations.length === 0 && (
            <Alert severity="info">
              No actionable recommendations were inferred
              for this selection.
            </Alert>
          )}

          {result.recommendations.map(recommendation => (
            <Alert
              key={recommendation.fact}
              severity={recommendation.severity}
            >
              <AlertTitle>
                {recommendation.title}
              </AlertTitle>

              {recommendation.message}

              {Boolean(
                recommendation.affected_times_gmt?.length
              ) && (
                <Typography
                  variant="caption"
                  sx={{ display: 'block', mt: 1 }}
                >
                  Affected periods:{' '}
                  {
                    recommendation.affected_times_gmt?.join(
                      ', '
                    )
                  } GMT
                </Typography>
              )}
            </Alert>
          ))}

        </Stack>
      </Paper>


      {/* Forward Chaining reasoning */}

      <Paper sx={{ p: 3 }}>
        <Stack spacing={3}>

          <Typography variant="h6">
            Explainable AI — Forward Chaining
          </Typography>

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

            {[
              {
                label: 'Rules fired',
                value:
                  result.reasoning.number_of_rules_fired,
              },
              {
                label: 'Inference iterations',
                value: result.reasoning.iterations,
              },
              {
                label: 'Inferred facts',
                value:
                  result.reasoning.inferred_facts.length,
              },
            ].map(item => (
              <Box
                key={item.label}
                sx={{
                  p: 2,
                  bgcolor: 'background.default',
                  borderRadius: 2,
                }}
              >
                <Typography color="text.secondary">
                  {item.label}
                </Typography>

                <Typography
                  variant="h4"
                  sx={{ mt: 1, fontWeight: 700 }}
                >
                  {item.value}
                </Typography>
              </Box>
            ))}

          </Box>


          {/* Activated rule identifiers */}

          <Box>
            <Typography
              variant="subtitle2"
              sx={{ mb: 1, fontWeight: 600 }}
            >
              Activated rule identifiers
            </Typography>

            <Box
              sx={{
                display: 'flex',
                flexWrap: 'wrap',
                gap: 1,
              }}
            >
              {result.reasoning.rules_fired.map(
                (rule, index) => (
                  <Chip
                    key={`${rule}-${index}`}
                    label={rule}
                    color="primary"
                    variant="outlined"
                  />
                )
              )}
            </Box>
          </Box>


          {/* Inferred facts */}

          <Accordion disableGutters>

            <AccordionSummary
              expandIcon={<ExpandMoreRoundedIcon />}
            >
              Inferred facts
            </AccordionSummary>

            <AccordionDetails>
              <Stack spacing={1}>

                {result.reasoning.inferred_facts.map(fact => (
                  <Typography
                    key={fact}
                    variant="body2"
                  >
                    • {fact.replace(/_/g, ' ')}
                  </Typography>
                ))}

              </Stack>
            </AccordionDetails>

          </Accordion>


          {/* Complete reasoning output */}

          <Accordion disableGutters>

            <AccordionSummary
              expandIcon={<ExpandMoreRoundedIcon />}
            >
              Complete inference trace
            </AccordionSummary>

            <AccordionDetails>
              <Box
                component="pre"
                sx={{
                  p: 2,
                  m: 0,
                  bgcolor: 'background.default',
                  fontSize: '0.8rem',
                  whiteSpace: 'pre-wrap',
                  overflowWrap: 'anywhere',
                  maxHeight: 500,
                  overflowY: 'auto',
                }}
              >
                {
                  JSON.stringify(
                    result.reasoning,
                    null,
                    2
                  )
                }
              </Box>
            </AccordionDetails>

          </Accordion>


          {/* Numerical evidence */}

          <Accordion disableGutters>

            <AccordionSummary
              expandIcon={<ExpandMoreRoundedIcon />}
            >
              Supporting numerical evidence
            </AccordionSummary>

            <AccordionDetails>
              <Box
                component="pre"
                sx={{
                  p: 2,
                  m: 0,
                  bgcolor: 'background.default',
                  fontSize: '0.8rem',
                  whiteSpace: 'pre-wrap',
                  overflowWrap: 'anywhere',
                  maxHeight: 500,
                  overflowY: 'auto',
                }}
              >
                {JSON.stringify(result.evidence, null, 2)}
              </Box>
            </AccordionDetails>

          </Accordion>

        </Stack>
      </Paper>


      {/* Reuse appliance scheduling result */}

      {result.appliance_schedule && (
        <ApplianceResult
          result={result.appliance_schedule}
        />
      )}


      {/* History confirmation */}

      {result.history_id !== undefined && (
        <Alert severity="success">
          This recommendation result has been saved
          to your personal history.
        </Alert>
      )}

      <Typography
        variant="caption"
        color="text.secondary"
      >
        Estimated electricity charges exclude standing charges.
        Potential appliance savings are separate estimates
        and are not deducted from the predicted household bill.
      </Typography>

    </Stack>
  )
}