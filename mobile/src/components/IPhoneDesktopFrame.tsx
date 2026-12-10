import React, { ReactNode } from "react";
import { Platform, StyleSheet, Text, useWindowDimensions, View } from "react-native";

interface Props {
  children: ReactNode;
  backendOnline: boolean;
}

/**
 * 画廊留白极简风格 iPhone 桌面预览容器：
 * 桌面大屏下呈现银白钛金属极简真机外框与柔和画廊灰底色；真机 iOS 下自动无边框全屏铺满。
 */
export function IPhoneDesktopFrame({ children, backendOnline }: Props) {
  const { width, height } = useWindowDimensions();
  const showDesktopFrame = Platform.OS === "web" && width >= 540;

  if (!showDesktopFrame) {
    return <View style={styles.nativeFullscreen}>{children}</View>;
  }

  const frameHeight = Math.min(856, Math.max(680, height - 56));

  return (
    <View style={styles.desktopBackdrop}>
      <View style={styles.desktopCaption}>
        <View
          style={[
            styles.statusDot,
            { backgroundColor: backendOnline ? "#10B981" : "#D4D4D0" },
          ]}
        />
        <Text style={styles.desktopCaptionText}>
          iOS Preview · {backendOnline ? "Engine Connected" : "Engine Offline"}
        </Text>
      </View>

      <View style={[styles.iphoneShell, { height: frameHeight }]}>
        {/* iOS 状态栏与灵动岛 */}
        <View style={styles.statusBar}>
          <Text style={styles.timeText}>9:41</Text>
          <View style={styles.dynamicIsland} />
          <View style={styles.batteryGroup}>
            <View style={styles.signalDot} />
            <View style={styles.batteryPill} />
          </View>
        </View>

        {/* 应用纯白主画布 */}
        <View style={styles.viewport}>{children}</View>

        {/* 底部 iOS Home Indicator */}
        <View style={styles.homeBarWrap}>
          <View style={styles.homeBar} />
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  nativeFullscreen: {
    flex: 1,
    backgroundColor: "#FFFFFF",
  },
  desktopBackdrop: {
    flex: 1,
    backgroundColor: "#F2F1ED",
    alignItems: "center",
    justifyContent: "center",
    paddingVertical: 12,
  },
  desktopCaption: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: "rgba(255, 255, 255, 0.85)",
    paddingHorizontal: 14,
    paddingVertical: 6,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: "#E5E4DF",
    marginBottom: 12,
  },
  statusDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    marginRight: 7,
  },
  desktopCaptionText: {
    color: "#575752",
    fontSize: 11,
    fontWeight: "500",
    letterSpacing: 0.4,
  },
  iphoneShell: {
    width: 400,
    backgroundColor: "#FFFFFF",
    borderRadius: 52,
    borderWidth: 7,
    borderColor: "#DFDED9",
    overflow: "hidden",
    shadowColor: "#111111",
    shadowOpacity: 0.08,
    shadowRadius: 40,
    shadowOffset: { width: 0, height: 20 },
  },
  statusBar: {
    height: 42,
    backgroundColor: "#FFFFFF",
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: 26,
    paddingTop: 6,
  },
  timeText: {
    color: "#111111",
    fontSize: 13,
    fontWeight: "600",
    width: 48,
    letterSpacing: -0.2,
  },
  dynamicIsland: {
    width: 106,
    height: 25,
    borderRadius: 16,
    backgroundColor: "#111111",
  },
  batteryGroup: {
    width: 48,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "flex-end",
    gap: 5,
  },
  signalDot: {
    width: 5,
    height: 5,
    borderRadius: 2.5,
    backgroundColor: "#111111",
  },
  batteryPill: {
    width: 20,
    height: 10,
    borderRadius: 3,
    backgroundColor: "#111111",
  },
  viewport: {
    flex: 1,
    backgroundColor: "#FFFFFF",
  },
  homeBarWrap: {
    height: 20,
    backgroundColor: "#FFFFFF",
    alignItems: "center",
    justifyContent: "center",
  },
  homeBar: {
    width: 124,
    height: 4,
    borderRadius: 2,
    backgroundColor: "#111111",
    opacity: 0.18,
  },
});
