import networkx as nx
from statistics import median


def prune_outliers(
    graph,
    clusters,
    max_weak_degree=2,
    strength_ratio=0.30,
    edge_ratio=0.50
):
    """Refine clusters using adaptive graph-based outlier pruning."""

    refined_clusters = []

    for cluster in clusters:

        subgraph = graph.subgraph(cluster)

        for component in nx.connected_components(subgraph):

            # Preserve small connected clusters
            if len(component) < 3:
                refined_clusters.append(set(component))
                continue

            scene_graph = subgraph.subgraph(component)

            # Weighted degree of every image
            strengths = dict(
                scene_graph.degree(weight="weight")
            )

            median_strength = median(strengths.values())

            # Median edge weight within the component
            median_edge = median(
                data["weight"]
                for _, _, data in scene_graph.edges(data=True)
            )

            weak_nodes = set()

            for node in scene_graph:

                degree = scene_graph.degree(node)

                strongest_edge = max(
                    data["weight"]
                    for _, _, data in
                    scene_graph.edges(node, data=True)
                )

                low_degree = degree <= max_weak_degree

                low_strength = (
                    strengths[node] <
                    strength_ratio * median_strength
                )

                weak_edge = (
                    strongest_edge <
                    edge_ratio * median_edge
                )

                # Remove only when all criteria indicate weakness
                if low_degree and low_strength and weak_edge:
                    weak_nodes.add(node)

            remaining = scene_graph.subgraph(
                set(component) - weak_nodes
            )

            # Preserve connected components after pruning
            refined_clusters.extend(
                set(c)
                for c in nx.connected_components(remaining)
            )

            # Represent rejected images as singleton clusters
            refined_clusters.extend(
                {node} for node in sorted(weak_nodes)
            )

    return refined_clusters