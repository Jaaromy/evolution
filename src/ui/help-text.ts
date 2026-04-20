export const HELP = {
  newSim:            'Start a new simulation with a fresh random seed',
  playPause:         'Pause or resume the simulation',
  speed:             'Simulation speed multiplier (1× = real-time)',
  mutationRate:      'Probability of a gene mutation per reproduction event (0–1)',
  stressorStrength:  'Environmental pressure that penalises low-resistance bacteria (0 = none, 1 = maximum)',
  histogram:         'Distribution of antibiotic resistance across the sampled population',
  shannonDiversity:  'Measure of genetic variety (0 = uniform clone, 1 = maximally diverse)',
  dominantGenome:    'Hash of the most common genome in the current sample',
  population:        'Total live bacteria count',
  phylogeny:         'Lineage tree of bacteria. Branches coloured by selected trait gene value. Mixed prune retains oldest and newest lineages.',
}

export const LABELS = {
  tick:                  'Tick:',
  newSim:                'New',
  play:                  '▶',
  pause:                 '⏸',
  speed:                 'Speed',
  mutationRate:          'Mutation Rate:',
  stressorStrength:      'Stressor Strength:',
  resistanceDistribution:'Resistance distribution',
  shannonDiversity:      'Shannon diversity:',
  dominantGenome:        'Dominant genome:',
  population:            'Population:',
}
