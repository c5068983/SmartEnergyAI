import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

import {
  CssBaseline,
  ThemeProvider,
} from '@mui/material'

import { BrowserRouter } from 'react-router-dom'

import App from './App'
import AuthProvider from './context/AuthProvider'

import { theme } from './theme/theme'

import './index.css'


createRoot(
  document.getElementById('root')!
).render(
  <StrictMode>

    <ThemeProvider theme={theme}>

      <CssBaseline />

      <BrowserRouter>

        <AuthProvider>

          <App />

        </AuthProvider>

      </BrowserRouter>

    </ThemeProvider>

  </StrictMode>
)