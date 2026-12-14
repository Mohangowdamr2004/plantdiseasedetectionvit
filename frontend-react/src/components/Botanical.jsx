// Original line-art botanical illustration (inline SVG, no external image): a seedling, leaf veins and a soft field horizon. Decorative only.
export default function Botanical({ className }) {
  return (
    <svg className={className} viewBox="0 0 480 360" fill="none" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="bt-hill1" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#3f9a5f" stopOpacity=".55" /><stop offset="1" stopColor="#1f4d3a" stopOpacity=".1" /></linearGradient>
        <linearGradient id="bt-hill2" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#5cbf7e" stopOpacity=".45" /><stop offset="1" stopColor="#1f4d3a" stopOpacity=".05" /></linearGradient>
        <radialGradient id="bt-sun" cx=".5" cy=".5" r=".5"><stop offset="0" stopColor="#ffe9a8" stopOpacity=".9" /><stop offset="1" stopColor="#ffe9a8" stopOpacity="0" /></radialGradient>
      </defs>
      <circle cx="372" cy="86" r="86" fill="url(#bt-sun)" />
      <path d="M0 250c60-34 120-40 190-18s120 20 180-8 80-26 110-14v150H0z" fill="url(#bt-hill2)" />
      <path d="M0 292c70-30 140-30 210-6s140 12 270-18v92H0z" fill="url(#bt-hill1)" />
      <g stroke="#bfe6cd" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" opacity=".95">
        <path d="M240 318V190" />
        <path d="M240 232c-46 2-78-22-84-62 44-2 78 20 84 62Z" fill="#3f9a5f" fillOpacity=".35" />
        <path d="M240 206c42 0 74-26 80-66-42-2-76 24-80 66Z" fill="#5cbf7e" fillOpacity=".4" />
        <path d="M240 190c-4-30 8-54 30-72 14 24 8 56-30 72Z" fill="#8ad7a5" fillOpacity=".4" />
        <path d="M240 232c-18-14-34-26-56-44M240 206c20-12 44-34 60-52M240 190c8-20 18-40 30-58" strokeWidth="1.4" opacity=".7" />
      </g>
      <g stroke="#bfe6cd" strokeWidth="1.6" strokeLinecap="round" opacity=".55">
        <path d="M70 230l-6-34M70 230l-24-24M70 230l20-26M420 250l-4-30M420 250l-22-20M420 250l22-18" />
      </g>
      <g stroke="#ffffff" strokeOpacity=".7" strokeWidth="2.4" strokeLinecap="round"><path d="M150 100h26M150 100v26M330 100h-26M330 100v26M150 280h26M150 280v-26M330 280h-26M330 280v-26" /></g>
    </svg>
  );
}
