import {
  Alert,
  Box,
  Button,
  CircularProgress,
  Stack,
} from '@mui/material'

import { Navigate, Outlet } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'

export default function ProtectedRoute() {
  const {
    user,
    loading,
    sessionError,
    retrySession,
  } = useAuth()

  if (loading) {
    return (
      <Box
        sx={{
          minHeight: '100vh',
          display: 'grid',
          placeItems: 'center',
        }}
      >
        <CircularProgress />
      </Box>
    )
  }

  if (sessionError) {
    return (
      <Box
        sx={{
          minHeight: '100vh',
          display: 'grid',
          placeItems: 'center',
          p: 3,
        }}
      >
        <Stack spacing={2}>
          <Alert severity="error">
            {sessionError}
          </Alert>

          <Button
            variant="contained"
            onClick={() => void retrySession()}
          >
            Retry connection
          </Button>
        </Stack>
      </Box>
    )
  }

  if (!user) {
    return <Navigate to="/login" replace />
  }

  return <Outlet />
}