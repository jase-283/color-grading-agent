import React, { useRef, useState } from "react";
import {
  ActivityIndicator,
  Image,
  LayoutChangeEvent,
  PanResponder,
  Pressable,
  StyleSheet,
  Text,
  View,
} from "react-native";

interface Props {
  originalUrl: string;
  gradedUrl: string | null;
  isGrading: boolean;
}

/**
 * 极简画廊级原图 / 成品图滑动对比器
 */
export function BeforeAfterSlider({ originalUrl, gradedUrl, isGrading }: Props) {
  const [containerWidth, setContainerWidth] = useState(350);
  const [splitRatio, setSplitRatio] = useState(0.5);
  const [holdingOriginal, setHoldingOriginal] = useState(false);

  const widthRef = useRef(350);
  const startRatioRef = useRef(0.5);

  const onLayout = (e: LayoutChangeEvent) => {
    const w = e.nativeEvent.layout.width;
    if (w > 0) {
      widthRef.current = w;
      setContainerWidth(w);
    }
  };

  const panResponder = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => true,
      onMoveShouldSetPanResponder: () => true,
      onPanResponderGrant: (evt) => {
        const locX = evt.nativeEvent.locationX;
        if (typeof locX === "number" && widthRef.current > 0) {
          const next = Math.max(0.03, Math.min(0.97, locX / widthRef.current));
          startRatioRef.current = next;
          setSplitRatio(next);
        }
      },
      onPanResponderMove: (_, gestureState) => {
        if (widthRef.current <= 0) return;
        const deltaRatio = gestureState.dx / widthRef.current;
        const next = Math.max(0.03, Math.min(0.97, startRatioRef.current + deltaRatio));
        setSplitRatio(next);
      },
      onPanResponderRelease: (_, gestureState) => {
        if (widthRef.current <= 0) return;
        const next = Math.max(
          0.03,
          Math.min(0.97, startRatioRef.current + gestureState.dx / widthRef.current)
        );
        startRatioRef.current = next;
      },
    })
  ).current;

  const effectiveRatio = !gradedUrl || holdingOriginal ? 1.0 : splitRatio;
  const splitPx = containerWidth * effectiveRatio;

  return (
    <View style={styles.wrapper} onLayout={onLayout}>
      <View style={styles.canvas} {...(gradedUrl ? panResponder.panHandlers : {})}>
        {/* 底层：3D LUT 成品图 */}
        <Image
          source={{ uri: gradedUrl || originalUrl }}
          style={styles.fullImage}
          resizeMode="cover"
        />

        {/* 顶层裁切：原图 */}
        {gradedUrl && (
          <View style={[styles.leftClip, { width: splitPx }]}>
            <Image
              source={{ uri: originalUrl }}
              style={[styles.fullImage, { width: containerWidth }]}
              resizeMode="cover"
            />
          </View>
        )}

        {/* 磨砂白极简标签 */}
        <View style={styles.labelLeft} pointerEvents="none">
          <Text style={styles.labelText}>ORIGINAL</Text>
        </View>
        {gradedUrl && !holdingOriginal && (
          <View style={styles.labelRight} pointerEvents="none">
            <Text style={styles.labelTextDark}>GRADED</Text>
          </View>
        )}

        {/* 纤细纯白分割线与极简触控圆环 */}
        {gradedUrl && !holdingOriginal && (
          <View style={[styles.dividerLine, { left: splitPx - 0.75 }]} pointerEvents="none">
            <View style={styles.handleCircle}>
              <View style={styles.handleBarLeft} />
              <View style={styles.handleBarRight} />
            </View>
          </View>
        )}

        {/* 处理中呼吸态轻柔磨砂浮层 */}
        {isGrading && (
          <View style={styles.processingOverlay} pointerEvents="none">
            <View style={styles.processingCapsule}>
              <ActivityIndicator size="small" color="#111111" />
              <Text style={styles.processingText}>调色渲染中</Text>
            </View>
          </View>
        )}
      </View>

      {gradedUrl && (
        <View style={styles.subBar}>
          <Text style={styles.subHint}>左右滑动画面对比</Text>
          <Pressable
            onPressIn={() => setHoldingOriginal(true)}
            onPressOut={() => setHoldingOriginal(false)}
            style={({ pressed }) => [styles.comparePill, pressed && styles.comparePillActive]}
          >
            <Text style={styles.comparePillText}>长按原图</Text>
          </Pressable>
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    width: "100%",
  },
  canvas: {
    width: "100%",
    height: 360,
    borderRadius: 20,
    overflow: "hidden",
    backgroundColor: "#F6F6F4",
    position: "relative",
  },
  fullImage: {
    width: "100%",
    height: "100%",
  },
  leftClip: {
    position: "absolute",
    left: 0,
    top: 0,
    bottom: 0,
    overflow: "hidden",
  },
  labelLeft: {
    position: "absolute",
    top: 12,
    left: 12,
    backgroundColor: "rgba(17, 17, 17, 0.52)",
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 999,
  },
  labelRight: {
    position: "absolute",
    top: 12,
    right: 12,
    backgroundColor: "rgba(255, 255, 255, 0.88)",
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 999,
  },
  labelText: {
    color: "#FFFFFF",
    fontSize: 9,
    fontWeight: "600",
    letterSpacing: 1.0,
  },
  labelTextDark: {
    color: "#111111",
    fontSize: 9,
    fontWeight: "700",
    letterSpacing: 1.0,
  },
  dividerLine: {
    position: "absolute",
    top: 0,
    bottom: 0,
    width: 1.5,
    backgroundColor: "rgba(255, 255, 255, 0.95)",
    alignItems: "center",
    justifyContent: "center",
  },
  handleCircle: {
    width: 32,
    height: 32,
    borderRadius: 16,
    backgroundColor: "#FFFFFF",
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 4,
    shadowColor: "#000000",
    shadowOpacity: 0.18,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 2 },
  },
  handleBarLeft: {
    width: 1.5,
    height: 10,
    borderRadius: 1,
    backgroundColor: "#111111",
  },
  handleBarRight: {
    width: 1.5,
    height: 10,
    borderRadius: 1,
    backgroundColor: "#111111",
  },
  processingOverlay: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: "rgba(255, 255, 255, 0.25)",
    alignItems: "center",
    justifyContent: "center",
  },
  processingCapsule: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    backgroundColor: "rgba(255, 255, 255, 0.94)",
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 999,
    shadowColor: "#000",
    shadowOpacity: 0.08,
    shadowRadius: 16,
    shadowOffset: { width: 0, height: 4 },
  },
  processingText: {
    color: "#111111",
    fontSize: 12,
    fontWeight: "600",
    letterSpacing: 0.3,
  },
  subBar: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    marginTop: 10,
    paddingHorizontal: 2,
  },
  subHint: {
    color: "#9A9A93",
    fontSize: 11,
    letterSpacing: 0.2,
  },
  comparePill: {
    backgroundColor: "#F5F5F3",
    paddingHorizontal: 11,
    paddingVertical: 5,
    borderRadius: 999,
  },
  comparePillActive: {
    backgroundColor: "#E5E5E0",
  },
  comparePillText: {
    color: "#333330",
    fontSize: 11,
    fontWeight: "500",
  },
});
