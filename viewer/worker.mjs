// The gates of a fit, worked out off the page: the search for the smallest ones can take seconds.
import {recover} from './solver.mjs';
onmessage = ({data: {plan, fit, settings}}) => postMessage(recover(plan, fit, settings));
