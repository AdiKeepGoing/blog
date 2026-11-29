'use strict';
importScripts('./warehouse-engine.js');
self.onmessage = function ({data: {id, method, algorithm}}) {
  try {
    const result = method === 'run' ? WarehouseSearch.solve(algorithm)
      : method === 'compare' ? WarehouseSearch.compare() : WarehouseSearch.scenario();
    self.postMessage({id, result});
  } catch (error) {
    self.postMessage({id, error: error.message});
  }
};
