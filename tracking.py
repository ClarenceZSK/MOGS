import cv2
from lightglue import LightGlue, SuperPoint
from lightglue.utils import numpy_image_to_torch, rbd


def filter_features_with_prosac(kpts0, kpts1, matches, threshold):
    """沿用原跟踪流程的基础矩阵估计参数，保留内点匹配。"""
    pairs = matches.cpu().numpy()
    points0 = kpts0.cpu().numpy()[pairs[:, 0], :2]
    points1 = kpts1.cpu().numpy()[pairs[:, 1], :2]
    fundamental, mask = cv2.findFundamentalMat(points0, points1, cv2.RHO, threshold, 0.99)
    return pairs[mask.ravel().astype(bool)], fundamental


class TrackingSystem:
    """用 SuperPoint 和 LightGlue 维护跨帧特征 ID 和像素观测。"""

    def __init__(self, device, superpoint_weights, max_keypoints=1024):
        self.device = device

        print("[Tracking] Loading SuperPoint...")
        self.extractor = SuperPoint(
            max_num_keypoints=max_keypoints,
            weights=superpoint_weights
        ).eval().to(device)

        print("[Tracking] Loading LightGlue...")
        self.matcher = LightGlue(features="superpoint").eval().to(device)

        self.feats_prev = None
        self.id_map_prev = {}
        self.next_pid = 0
        self.feature_obs = {}  # pid -> {frame_id: (u, v)}

    def initialize_first_frame(self, image_bgr, frame_id=0):
        """初始化第一帧，建立初始特征点"""

        image_tensor = numpy_image_to_torch(image_bgr)
        feats = self.extractor.extract(image_tensor.to(self.device))
        feats_rbd = rbd(feats)
        kpts = feats_rbd["keypoints"]

        self.id_map_prev = {i: i for i in range(kpts.shape[0])}
        self.next_pid = kpts.shape[0]

        for idx, pid in self.id_map_prev.items():
            x, y = kpts[idx].cpu().numpy()
            self.feature_obs[pid] = {frame_id: (float(x), float(y))}

        self.feats_prev = feats
        return self.id_map_prev

    def process_frame(self, image_bgr, frame_id):
        """跟踪当前帧，返回关键点索引到全局点 ID 的映射。"""

        image_tensor = numpy_image_to_torch(image_bgr)

        feats_curr = self.extractor.extract(image_tensor.to(self.device))

        matches01 = self.matcher({"image0": self.feats_prev, "image1": feats_curr})
        feats0_m, feats1_m, matches01 = [rbd(x) for x in [self.feats_prev, feats_curr, matches01]]
        kpts0 = feats0_m["keypoints"]
        kpts1 = feats1_m["keypoints"]
        matches = matches01["matches"]

        # 估计基础矩阵至少需要 7 对匹配点。
        if len(matches) < 7:
            print("  [Tracking] Too few matches. Starting new tracks.")
            matches = ()
        else:
            matches, _ = filter_features_with_prosac(kpts0, kpts1, matches, threshold=1.0)

        # 匹配点沿用原 ID，新点分配全局唯一 ID。
        id_map_curr = {}
        for a, b in matches:
            id_map_curr[b] = self.id_map_prev[a]
        for idx1 in range(kpts1.shape[0]):
            if idx1 not in id_map_curr:
                id_map_curr[idx1] = self.next_pid
                self.next_pid += 1

        for idx1, pid in id_map_curr.items():
            x, y = kpts1[idx1].cpu().numpy()
            if pid not in self.feature_obs:
                self.feature_obs[pid] = {}
            self.feature_obs[pid][frame_id] = (float(x), float(y))

        self.id_map_prev = id_map_curr
        self.feats_prev = feats_curr
        return id_map_curr

    def get_feature_observations(self, pid):
        """获取某个特征点的所有观测"""
        return self.feature_obs.get(pid, {})

    def get_all_observations(self):
        """获取所有特征点的观测"""
        return self.feature_obs
