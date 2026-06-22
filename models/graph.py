"""
graph.py
========

Grafo do esqueleto Libras: 65 nós (23 pose upper-body + 21 mão esquerda
+ 21 mão direita), arestas de osso real + duas pontes do punho da pose
para o punho da mão (necessárias porque o MediaPipe entrega as mãos como
sub-grafos desconectados da pose).

Saída principal: matriz de adjacência (V, V) normalizada para CTR-GCN
(loops + simétrica, com decomposição em três sub-grafos: self, inward,
outward — convenção do ST-GCN/CTR-GCN).

Layout dos índices (compatível com selecionar_sem_rosto, D=195):
    pose:     0..22   (3 coords cada → features 0..68)
    hand_l:  23..43   (3 coords cada → features 69..131)
    hand_r:  44..64   (3 coords cada → features 132..194)

Pose MediaPipe upper-body (23 landmarks):
    0  nose          11 left_shoulder   17 left_pinky
    1  left_eye_in   12 right_shoulder  18 right_pinky
    2  left_eye      13 left_elbow      19 left_index
    3  left_eye_out  14 right_elbow     20 right_index
    4  right_eye_in  15 left_wrist      21 left_thumb
    5  right_eye     16 right_wrist     22 right_thumb
    6  right_eye_out
    7  left_ear
    8  right_ear
    9  mouth_left
    10 mouth_right

Mão MediaPipe (21 landmarks por mão):
    0  punho       1-4 polegar    5-8 indicador    9-12 médio
    13-16 anelar   17-20 mindinho

Convenção: arestas direcionais "inward" apontam dos extremos para o tronco
(efetivo eixo de movimento que o GCN persegue). "Outward" é o reverso.
"""

from __future__ import annotations

import numpy as np

# ============================================================
# Índices base
# ============================================================
N_POSE = 23
N_HAND = 21
N_NODES = N_POSE + N_HAND + N_HAND  # 65

# offsets para cada parte
POSE_OFFSET = 0
HL_OFFSET = N_POSE
HR_OFFSET = N_POSE + N_HAND

# índices úteis da pose
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
HAND_WRIST_LOCAL = 0  # punho dentro do sub-grafo da mão

# ============================================================
# Arestas (direcionais: filho → pai, "inward")
# ============================================================
def _pose_edges():
    """Arestas inward da pose upper-body. Pais aproximam o tronco/cabeça."""
    return [
        # face → centro
        (1, 0), (2, 1), (3, 2),         # olho esquerdo
        (4, 0), (5, 4), (6, 5),         # olho direito
        (7, 3), (8, 6),                  # orelhas
        (9, 0), (10, 0),                 # boca
        # tronco
        (11, 0), (12, 0),                # ombros → nariz (proxy do tronco)
        # braços
        (13, 11), (15, 13),              # ombro_e → cotovelo_e → punho_e
        (14, 12), (16, 14),              # ombro_d → cotovelo_d → punho_d
        # extremidades da mão na pose (mindinho/indicador/polegar)
        (17, 15), (19, 15), (21, 15),    # esquerda
        (18, 16), (20, 16), (22, 16),    # direita
    ]


def _hand_edges_local():
    """Arestas inward dentro do sub-grafo de uma mão (21 nós, 0..20)."""
    return [
        # polegar
        (1, 0), (2, 1), (3, 2), (4, 3),
        # indicador
        (5, 0), (6, 5), (7, 6), (8, 7),
        # médio
        (9, 0), (10, 9), (11, 10), (12, 11),
        # anelar
        (13, 0), (14, 13), (15, 14), (16, 15),
        # mindinho
        (17, 0), (18, 17), (19, 18), (20, 19),
    ]


def build_edges():
    """Lista de arestas (i, j) inward sobre os 65 nós (i = filho, j = pai)."""
    edges = list(_pose_edges())

    # mão esquerda: arestas locais shifted + ponte punho-pose ↔ punho-mão
    for c, p in _hand_edges_local():
        edges.append((HL_OFFSET + c, HL_OFFSET + p))
    edges.append((HL_OFFSET + HAND_WRIST_LOCAL, POSE_LEFT_WRIST))

    # mão direita
    for c, p in _hand_edges_local():
        edges.append((HR_OFFSET + c, HR_OFFSET + p))
    edges.append((HR_OFFSET + HAND_WRIST_LOCAL, POSE_RIGHT_WRIST))

    return edges


# ============================================================
# Adjacência multi-subgrafo (convenção ST-GCN / CTR-GCN)
# ============================================================
def get_adjacency(num_nodes: int = N_NODES) -> np.ndarray:
    """
    Retorna A com 3 subgrafos: self, inward, outward.
    Shape: (3, V, V), normalizado por D^{-1/2} A D^{-1/2}.

    O CTR-GCN parte dessas três adjacências como "topologia base" e aprende
    refinamentos por canal sobre elas.
    """
    edges = build_edges()
    V = num_nodes
    self_link = np.eye(V, dtype=np.float32)
    inward = np.zeros((V, V), dtype=np.float32)
    outward = np.zeros((V, V), dtype=np.float32)
    for c, p in edges:
        inward[c, p] = 1.0
        outward[p, c] = 1.0

    A = np.stack([self_link, inward, outward], axis=0)  # (3, V, V)

    # normaliza cada subgrafo: D^{-1/2} A D^{-1/2}, com auto-loop por estabilidade
    A_norm = np.zeros_like(A)
    for k in range(A.shape[0]):
        Ak = A[k] + np.eye(V, dtype=np.float32) * (k != 0)  # self já é I
        deg = Ak.sum(axis=1)
        deg_inv_sqrt = np.where(deg > 0, deg ** -0.5, 0.0)
        D_inv_sqrt = np.diag(deg_inv_sqrt)
        A_norm[k] = D_inv_sqrt @ Ak @ D_inv_sqrt
    return A_norm  # (3, V, V)


# ============================================================
# Mapeamento das 195 features → 65 nós × 3 coords
# ============================================================
def feat_to_node_xyz(x: np.ndarray) -> np.ndarray:
    """
    (T, 195)  ->  (T, 65, 3).
    Reorganiza features achatadas em formato grafo-temporal.
    """
    T, D = x.shape
    if D != 3 * N_NODES:
        raise ValueError(f"esperava D={3*N_NODES}, recebi D={D}")
    return x.reshape(T, N_NODES, 3)


def node_xyz_to_feat(x: np.ndarray) -> np.ndarray:
    """(T, 65, 3) -> (T, 195)."""
    T, V, C = x.shape
    if V != N_NODES or C != 3:
        raise ValueError(f"esperava (T, {N_NODES}, 3), recebi {x.shape}")
    return x.reshape(T, V * C)


# ============================================================
# Pares (filho, pai) para cálculo de "bone" features
# ============================================================
def bone_pairs() -> np.ndarray:
    """
    Lista (V, 2) com pai de cada nó. Para a raiz (nariz=0), pai=0
    (vetor zero como convenção).
    """
    parents = np.arange(N_NODES, dtype=np.int64)  # default: si mesmo
    for c, p in build_edges():
        parents[c] = p
    return parents


if __name__ == "__main__":
    A = get_adjacency()
    print(f"A shape:    {A.shape}")
    print(f"V (nós):    {N_NODES}")
    print(f"arestas:    {len(build_edges())}")
    parents = bone_pairs()
    raizes = np.where(parents == np.arange(N_NODES))[0]
    print(f"raízes (sem pai): {raizes.tolist()}")
