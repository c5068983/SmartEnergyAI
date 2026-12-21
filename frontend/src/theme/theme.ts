import { createTheme } from '@mui/material/styles'

export const theme = createTheme({
  palette: {
    mode: 'light',

    primary: {
      main: '#087F5B',
      light: '#E6F6EF',
      dark: '#056044',
      contrastText: '#FFFFFF',
    },

    secondary: {
      main: '#5364CC',
    },

    background: {
      default: '#F4F7FA',
      paper: '#FFFFFF',
    },

    text: {
      primary: '#142536',
      secondary: '#607184',
    },

    success: {
      main: '#15803D',
    },

    warning: {
      main: '#B45309',
    },

    error: {
      main: '#DC2626',
    },

    divider: '#E2E8F0',
  },

  typography: {
    fontFamily:
      'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',

    h4: {
      fontSize: '1.75rem',
      fontWeight: 700,
      letterSpacing: '-0.025em',
    },

    h5: {
      fontWeight: 700,
      letterSpacing: '-0.015em',
    },

    h6: {
      fontWeight: 600,
    },

    button: {
      textTransform: 'none',
      fontWeight: 600,
    },
  },

  shape: {
    borderRadius: 10,
  },

  components: {
    MuiButton: {
      defaultProps: {
        disableElevation: true,
      },

      styleOverrides: {
        root: {
          borderRadius: 8,
          padding: '10px 20px',
        },
      },
    },

    MuiPaper: {
      styleOverrides: {
        root: {
          backgroundImage: 'none',
        },
      },
    },

    MuiCard: {
      styleOverrides: {
        root: {
          border: '1px solid #E2E8F0',
          boxShadow: '0 2px 8px rgba(20, 37, 54, 0.04)',
        },
      },
    },

    MuiTextField: {
      defaultProps: {
        fullWidth: true,
        size: 'small',
      },
    },
  },
})