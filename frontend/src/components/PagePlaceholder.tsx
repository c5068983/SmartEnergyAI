import {
  Box,
  Paper,
  Typography,
} from '@mui/material'


interface PagePlaceholderProps {
  title: string
  description: string
}


export default function PagePlaceholder({
  title,
  description,
}: PagePlaceholderProps) {

  return (

    <Box>

      <Typography
        variant="h4"
        sx={{ mb: 1 }}
      >
        {title}
      </Typography>

      <Typography
        color="text.secondary"
        sx={{ mb: 3 }}
      >
        {description}
      </Typography>

      <Paper
        variant="outlined"
        sx={{
          minHeight: 240,
          p: 4,
          display: 'grid',
          placeItems: 'center',
          textAlign: 'center',
        }}
      >

        <Typography color="text.secondary">
          This page will be connected in the next development modules.
        </Typography>

      </Paper>

    </Box>

  )
}