# width-topo
The code for " Topology-Guaranteed Image Segmentation: Enforcing Connectivity, Genus, and Width Constraints ", published in " SIAM Journal on Imaging Sciences "

# Prerequisites: TopologyLayer Installation
Before using this repository, you must install the [TopologyLayer](https://github.com/bruel-gabrielsson/TopologyLayer) library.
Please follow the (Optional) Compiling C++ Extensions method described in that project (rather than the pip installation).

# Optional: Adding Width Information to Topology
If you need to incorporate width information into your topological features, you must patch the TopologyLayer source code:

## Replace the original sublevel.py file in the TopologyLayer installation(located at TopologyLayer/tree/master/topologylayer/functional/sublevel.py)
with the sublevel.py file provided in this repository (topoloss/sublevel.py).

## After the replacement, recompile and reinstall the TopologyLayer library following the same C++ extension steps.
