/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ['./app/**/*.{js,jsx,ts,tsx}', './components/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        bg: '#09090B',
        obsidian: '#09090B',
        surface: '#141418',
        raised: '#1B1B20',
        line: 'rgba(255,255,255,0.08)',
        border: 'rgba(255,255,255,0.08)',
        ink: '#F7F7F5',
        muted: '#A3A39C',
        faint: '#8C8C84',
        champagne: '#E2B86B',
        accent: '#E2B86B',
        danger: '#E58A7B',
        ok: '#9FCFA8',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        serif: ['"Instrument Serif"', 'Georgia', 'serif'],
        display: ['"Instrument Serif"', 'Georgia', 'serif'],
      },
      // Nothing in the app is smaller than 13px.
      fontSize: {
        xs: ['13px', { lineHeight: '1.5' }],
        sm: ['14px', { lineHeight: '1.55' }],
        base: ['16px', { lineHeight: '1.6' }],
      },
      animation: { 'fade-in': 'fadeIn 0.4s ease-out' },
      keyframes: { fadeIn: { '0%': { opacity: '0' }, '100%': { opacity: '1' } } },
    },
  },
  plugins: [],
}
