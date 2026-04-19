import { useEffect, useRef } from 'react'
import * as d3 from 'd3'
import { useSimStore } from '../state/store'
import { HELP, LABELS } from './help-text'

const W = 280, H = 80, MARGIN = { top: 4, right: 4, bottom: 16, left: 24 }

export function HistogramPanel() {
  const svgRef = useRef<SVGSVGElement>(null)
  const stats = useSimStore(s => s.stats)

  useEffect(() => {
    if (!svgRef.current || !stats) return
    const svg = d3.select(svgRef.current)
    svg.selectAll('*').remove()

    const data = stats.traitHistograms.resistance
    if (!data.length) return

    const x = d3.scaleBand().domain(data.map((_, i) => String(i))).range([MARGIN.left, W - MARGIN.right]).padding(0.1)
    const y = d3.scaleLinear().domain([0, d3.max(data) ?? 1]).range([H - MARGIN.bottom, MARGIN.top])

    svg.append('g').attr('transform', `translate(0,${H - MARGIN.bottom})`).call(d3.axisBottom(x).tickValues([]).tickSize(0))
    svg.append('g').attr('transform', `translate(${MARGIN.left},0)`).call(d3.axisLeft(y).ticks(3))
    svg.selectAll('rect').data(data).join('rect')
      .attr('x', (_, i) => x(String(i))!)
      .attr('y', d => y(d))
      .attr('width', x.bandwidth())
      .attr('height', d => H - MARGIN.bottom - y(d))
      .attr('fill', '#4dabf7')
  }, [stats])

  return (
    <div title={HELP.histogram} style={{ background: '#111', borderRadius: 4, padding: 4 }}>
      <div style={{ fontSize: 10, color: '#888', marginLeft: MARGIN.left }}>{LABELS.resistanceDistribution}</div>
      <svg ref={svgRef} width={W} height={H} />
    </div>
  )
}
