import * as ImagePicker from "expo-image-picker";
import { StatusBar } from "expo-status-bar";
import React, { useEffect, useState } from "react";
import {
  Linking,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import {
  checkBackendHealth,
  createSessionWithPhoto,
  fetchSessionDetail,
  PickedPhotoAsset,
  resolveMediaUrl,
  rollbackCheckpoint,
  streamAutoGrade,
  streamChatRefine,
} from "./src/api";
import { AgentTraceModal } from "./src/components/AgentTraceModal";
import { BeforeAfterSlider } from "./src/components/BeforeAfterSlider";
import { IPhoneDesktopFrame } from "./src/components/IPhoneDesktopFrame";
import { StyleLibraryModal } from "./src/components/StyleLibraryModal";
import type {
  CheckpointItem,
  ContextPruningMetrics,
  HarnessSSEEvent,
} from "./src/types";

const QUICK_TWEAK_CHIPS = [
  "肤色更清透自然",
  "整体偏暖阳胶片感",
  "提亮暗部保留细节",
  "降低饱和更克制耐看",
];

export default function App() {
  const [backendOnline, setBackendOnline] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [originalUrl, setOriginalUrl] = useState<string | null>(null);
  const [gradedUrl, setGradedUrl] = useState<string | null>(null);
  const [lutUrl, setLutUrl] = useState<string | null>(null);
  const [matchedStyleName, setMatchedStyleName] = useState<string | null>(null);
  const [agentReply, setAgentReply] = useState<string>("");
  const [liveStatus, setLiveStatus] = useState<string>("");
  const [hasError, setHasError] = useState<boolean>(false);
  const [isWorking, setIsWorking] = useState(false);

  const [events, setEvents] = useState<HarnessSSEEvent[]>([]);
  const [pruningMetrics, setPruningMetrics] = useState<ContextPruningMetrics | null>(null);
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);
  const [activeVersion, setActiveVersion] = useState<number>(0);

  const [chatInput, setChatInput] = useState("");
  const [traceModalOpen, setTraceModalOpen] = useState(false);
  const [styleModalOpen, setStyleModalOpen] = useState(false);

  useEffect(() => {
    let mounted = true;
    const probe = async () => {
      const ok = await checkBackendHealth();
      if (mounted) setBackendOnline(ok);
    };
    probe();
    const timer = setInterval(probe, 5000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const refreshSessionCheckpoints = async (sid: string) => {
    try {
      const detail = await fetchSessionDetail(sid);
      setCheckpoints(detail.checkpoints || []);
      if (detail.matched_style_name) setMatchedStyleName(detail.matched_style_name);
      if (detail.latest_checkpoint) {
        setActiveVersion(detail.latest_checkpoint.version_num);
        const fin = resolveMediaUrl(detail.latest_checkpoint.finished_image_url);
        if (fin) setGradedUrl(fin);
        setLutUrl(resolveMediaUrl(detail.latest_checkpoint.lut_cube_url));
      }
    } catch {
      // ignore
    }
  };

  const handleIncomingEvent = (ev: HarnessSSEEvent) => {
    setEvents((prev) => [...prev, ev]);
    if (ev.event === "context_pruned") {
      setPruningMetrics(ev.data as ContextPruningMetrics);
    } else if (ev.event === "agent_thinking") {
      setLiveStatus(String(ev.data.thought || "正在构思色彩方案..."));
    } else if (ev.event === "tool_called") {
      const toolMap: Record<string, string> = {
        analyze_uploaded_photo: "正在分析画面曝光分布与色温平衡...",
        search_matching_styles: "正在从样片知识库匹配最佳风格...",
        render_with_params: "正在烘焙 33³ 3D LUT 并渲染样张...",
        review_with_critic_subagent: "独立审美质检子 Agent 复核中...",
      };
      setLiveStatus(toolMap[ev.data.tool_name] || `正在执行 ${ev.data.tool_name}...`);
    } else if (ev.event === "tool_result" && ev.data.tool_name === "render_with_params") {
      const meta = ev.data.metadata || {};
      const preview = resolveMediaUrl(meta.preview_image_url);
      if (preview) setGradedUrl(preview);
      if (meta.style_name) setMatchedStyleName(meta.style_name);
    } else if (ev.event === "checkpoint_saved") {
      const fin = resolveMediaUrl(ev.data.finished_image_url);
      if (fin) setGradedUrl(fin);
      setLutUrl(resolveMediaUrl(ev.data.lut_cube_url));
      if (ev.data.matched_style_name) setMatchedStyleName(ev.data.matched_style_name);
      if (ev.data.version_num) setActiveVersion(ev.data.version_num);
      if (ev.data.token_metrics) setPruningMetrics(ev.data.token_metrics);
    } else if (ev.event === "agent_completed") {
      setAgentReply(String(ev.data.final_reply || ""));
      setLiveStatus("已完成调色交付");
    } else if (ev.event === "error") {
      setHasError(true);
      setLiveStatus(String(ev.data.message || "调色请求未能完成"));
    }
  };

  const startPhotoGradingFlow = async (asset: PickedPhotoAsset) => {
    setIsWorking(true);
    setHasError(false);
    setEvents([]);
    setGradedUrl(null);
    setLutUrl(null);
    setMatchedStyleName(null);
    setAgentReply("");
    setOriginalUrl(asset.uri);
    setLiveStatus("正在导入照片...");

    try {
      const created = await createSessionWithPhoto(asset);
      setSessionId(created.session_id);
      const serverOrig = resolveMediaUrl(created.original_image_url);
      if (serverOrig) setOriginalUrl(serverOrig);

      await streamAutoGrade(created.session_id, handleIncomingEvent);
      await refreshSessionCheckpoints(created.session_id);
    } catch (e: any) {
      setHasError(true);
      setLiveStatus(e?.message || "连接后端失败");
    } finally {
      setIsWorking(false);
    }
  };

  const handlePickFromAlbum = async () => {
    const res = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ["images"],
      quality: 1,
    });
    if (res.canceled || !res.assets?.length) return;
    const a = res.assets[0];
    await startPhotoGradingFlow({
      uri: a.uri,
      fileName: a.fileName || "album_photo.jpg",
      mimeType: a.mimeType || "image/jpeg",
      file: (a as any).file,
    });
  };

  const handleSendRefine = async (customText?: string) => {
    const text = (customText ?? chatInput).trim();
    if (!text || !sessionId || isWorking) return;
    setChatInput("");
    setHasError(false);
    setIsWorking(true);
    setLiveStatus(`正在按「${text}」精调色彩...`);
    try {
      await streamChatRefine(sessionId, text, handleIncomingEvent);
      await refreshSessionCheckpoints(sessionId);
    } catch (e: any) {
      setHasError(true);
      setLiveStatus(e?.message || "微调请求失败");
    } finally {
      setIsWorking(false);
    }
  };

  const handleRollback = async (targetCpId: string) => {
    if (!sessionId) return;
    await rollbackCheckpoint(sessionId, targetCpId);
    await refreshSessionCheckpoints(sessionId);
    setTraceModalOpen(false);
  };

  return (
    <IPhoneDesktopFrame backendOnline={backendOnline}>
      <StatusBar style="dark" />
      <View style={styles.screen}>
        {/* 极简顶部栏 */}
        <View style={styles.header}>
          <View>
            <Text style={styles.wordmark}>LUMEN</Text>
            <Text style={styles.tagline}>COLOR STUDIO · 3D LUT</Text>
          </View>
          <View style={styles.headerRight}>
            {originalUrl && (
              <Pressable onPress={handlePickFromAlbum} style={styles.ghostPill}>
                <Text style={styles.ghostPillText}>换图</Text>
              </Pressable>
            )}
            <Pressable onPress={() => setStyleModalOpen(true)} style={styles.ghostPill}>
              <Text style={styles.ghostPillText}>风格库</Text>
            </Pressable>
          </View>
        </View>

        <ScrollView
          style={styles.scroll}
          contentContainerStyle={styles.scrollContent}
          keyboardShouldPersistTaps="handled"
          showsVerticalScrollIndicator={false}
        >
          {!originalUrl ? (
            /* 纯白画廊留白空状态 */
            <Pressable onPress={handlePickFromAlbum} style={styles.galleryDropzone}>
              <View style={styles.plusCircle}>
                <Text style={styles.plusIcon}>+</Text>
              </View>
              <Text style={styles.heroTitle}>选择一张照片</Text>
              <Text style={styles.heroSubtitle}>
                识别画面光影与场景，自动检索最契合的样片风格并烘焙无损 3D LUT 成品图
              </Text>
              <View style={styles.blackCtaPill}>
                <Text style={styles.blackCtaText}>打开相册</Text>
              </View>
            </Pressable>
          ) : (
            <>
              {/* 主照片前后对比画布 */}
              <BeforeAfterSlider
                originalUrl={originalUrl}
                gradedUrl={gradedUrl}
                isGrading={isWorking}
              />

              {/* 作品信息与导出栏 */}
              <View style={styles.metaBar}>
                <View style={styles.styleInfoRow}>
                  <Text style={styles.styleTitle} numberOfLines={1}>
                    {matchedStyleName || "正在匹配样片风格"}
                  </Text>
                  {activeVersion > 0 && (
                    <View style={styles.versionBadge}>
                      <Text style={styles.versionBadgeText}>v{activeVersion}</Text>
                    </View>
                  )}
                </View>

                <View style={styles.exportGroup}>
                  {lutUrl && (
                    <Pressable
                      onPress={() => Linking.openURL(lutUrl)}
                      style={styles.outlineActionBtn}
                    >
                      <Text style={styles.outlineActionText}>.CUBE</Text>
                    </Pressable>
                  )}
                  {gradedUrl && (
                    <Pressable
                      onPress={() => Linking.openURL(gradedUrl)}
                      style={styles.darkActionBtn}
                    >
                      <Text style={styles.darkActionText}>保存成片</Text>
                    </Pressable>
                  )}
                </View>
              </View>

              {/* 极简轻柔灰底 Agent 审美笔记与轨迹入口 */}
              <Pressable
                onPress={() => setTraceModalOpen(true)}
                style={[styles.noteCard, hasError && styles.noteCardError]}
              >
                <View style={styles.noteTopRow}>
                  <Text style={styles.noteLabel}>
                    {hasError ? "配置提示" : isWorking ? "调色进度" : "调色师笔记"}
                  </Text>
                  <Text style={styles.traceEntryText}>
                    {pruningMetrics && pruningMetrics.saved_ratio > 0
                      ? `已省 ${Math.round(pruningMetrics.saved_ratio * 100)}% Token · `
                      : ""}
                    轨迹与版本 ›
                  </Text>
                </View>
                <Text
                  style={[styles.noteBodyText, hasError && styles.noteErrorText]}
                  numberOfLines={3}
                >
                  {isWorking ? liveStatus : agentReply || liveStatus}
                </Text>
              </Pressable>

              {/* 柔和胶囊微调灵感词 */}
              {gradedUrl && (
                <View style={styles.inspirationWrap}>
                  <ScrollView
                    horizontal
                    showsHorizontalScrollIndicator={false}
                    contentContainerStyle={styles.chipsRow}
                  >
                    {QUICK_TWEAK_CHIPS.map((chip) => (
                      <Pressable
                        key={chip}
                        disabled={isWorking}
                        onPress={() => handleSendRefine(chip)}
                        style={styles.whisperChip}
                      >
                        <Text style={styles.whisperChipText}>{chip}</Text>
                      </Pressable>
                    ))}
                  </ScrollView>
                </View>
              )}
            </>
          )}
        </ScrollView>

        {/* 底部悬浮极简微调输入栏 */}
        {originalUrl && (
          <View style={styles.footerBar}>
            <View style={styles.inputShell}>
              <TextInput
                value={chatInput}
                onChangeText={setChatInput}
                editable={!isWorking && !!gradedUrl}
                placeholder={gradedUrl ? "描述微调想法，例如：肤色再暖一点..." : "等待调色完成..."}
                placeholderTextColor="#A1A19A"
                style={styles.textInput}
                onSubmitEditing={() => handleSendRefine()}
              />
              <Pressable
                disabled={isWorking || !gradedUrl || !chatInput.trim()}
                onPress={() => handleSendRefine()}
                style={[
                  styles.sendPill,
                  (isWorking || !gradedUrl || !chatInput.trim()) && styles.sendPillDisabled,
                ]}
              >
                <Text style={styles.sendPillText}>微调</Text>
              </Pressable>
            </View>
          </View>
        )}

        <AgentTraceModal
          visible={traceModalOpen}
          onClose={() => setTraceModalOpen(false)}
          events={events}
          pruningMetrics={pruningMetrics}
          checkpoints={checkpoints}
          activeVersion={activeVersion}
          onRollback={handleRollback}
        />

        <StyleLibraryModal
          visible={styleModalOpen}
          onClose={() => setStyleModalOpen(false)}
        />
      </View>
    </IPhoneDesktopFrame>
  );
}

const styles = StyleSheet.create({
  screen: {
    flex: 1,
    backgroundColor: "#FFFFFF",
  },
  header: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: 20,
    paddingTop: Platform.OS === "ios" ? 50 : 14,
    paddingBottom: 12,
  },
  wordmark: {
    color: "#111111",
    fontSize: 19,
    fontWeight: "700",
    letterSpacing: 2.4,
  },
  tagline: {
    color: "#9A9A93",
    fontSize: 9,
    fontWeight: "600",
    letterSpacing: 1.4,
    marginTop: 2,
  },
  headerRight: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  ghostPill: {
    backgroundColor: "#F5F5F3",
    paddingHorizontal: 13,
    paddingVertical: 7,
    borderRadius: 999,
  },
  ghostPillText: {
    color: "#111111",
    fontSize: 12,
    fontWeight: "600",
  },
  scroll: {
    flex: 1,
  },
  scrollContent: {
    paddingHorizontal: 20,
    paddingTop: 6,
    paddingBottom: 24,
  },
  galleryDropzone: {
    marginTop: 28,
    height: 440,
    backgroundColor: "#F8F8F6",
    borderRadius: 24,
    borderWidth: 1,
    borderColor: "#ECECE7",
    paddingHorizontal: 32,
    alignItems: "center",
    justifyContent: "center",
  },
  plusCircle: {
    width: 52,
    height: 52,
    borderRadius: 26,
    backgroundColor: "#FFFFFF",
    borderWidth: 1,
    borderColor: "#E5E5E0",
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 20,
    shadowColor: "#000",
    shadowOpacity: 0.04,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 4 },
  },
  plusIcon: {
    color: "#111111",
    fontSize: 24,
    fontWeight: "300",
    marginTop: -2,
  },
  heroTitle: {
    color: "#111111",
    fontSize: 18,
    fontWeight: "600",
    letterSpacing: 0.2,
    marginBottom: 10,
  },
  heroSubtitle: {
    color: "#8A8A83",
    fontSize: 12,
    lineHeight: 19,
    textAlign: "center",
    marginBottom: 28,
  },
  blackCtaPill: {
    backgroundColor: "#111111",
    paddingHorizontal: 28,
    paddingVertical: 13,
    borderRadius: 999,
  },
  blackCtaText: {
    color: "#FFFFFF",
    fontSize: 13,
    fontWeight: "600",
    letterSpacing: 0.5,
  },
  metaBar: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    marginTop: 16,
    gap: 10,
  },
  styleInfoRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 7,
    flex: 1,
  },
  styleTitle: {
    color: "#111111",
    fontSize: 15,
    fontWeight: "600",
    flexShrink: 1,
  },
  versionBadge: {
    backgroundColor: "#F2F2EE",
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 999,
  },
  versionBadgeText: {
    color: "#575752",
    fontSize: 10,
    fontWeight: "600",
  },
  exportGroup: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
  },
  outlineActionBtn: {
    paddingHorizontal: 11,
    paddingVertical: 7,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: "#DCDCD6",
  },
  outlineActionText: {
    color: "#111111",
    fontSize: 11,
    fontWeight: "600",
    letterSpacing: 0.5,
  },
  darkActionBtn: {
    backgroundColor: "#111111",
    paddingHorizontal: 14,
    paddingVertical: 7,
    borderRadius: 999,
  },
  darkActionText: {
    color: "#FFFFFF",
    fontSize: 11,
    fontWeight: "600",
  },
  noteCard: {
    marginTop: 14,
    backgroundColor: "#F7F7F5",
    borderRadius: 16,
    padding: 14,
  },
  noteCardError: {
    backgroundColor: "#FDF4F2",
  },
  noteTopRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    marginBottom: 6,
  },
  noteLabel: {
    color: "#8E8E87",
    fontSize: 11,
    fontWeight: "600",
    letterSpacing: 0.4,
  },
  traceEntryText: {
    color: "#575752",
    fontSize: 11,
    fontWeight: "500",
  },
  noteBodyText: {
    color: "#272725",
    fontSize: 12,
    lineHeight: 18,
  },
  noteErrorText: {
    color: "#B93829",
  },
  inspirationWrap: {
    marginTop: 14,
  },
  chipsRow: {
    gap: 8,
    paddingRight: 10,
  },
  whisperChip: {
    backgroundColor: "#F5F5F3",
    paddingHorizontal: 13,
    paddingVertical: 8,
    borderRadius: 999,
  },
  whisperChipText: {
    color: "#444440",
    fontSize: 11,
    fontWeight: "500",
  },
  footerBar: {
    paddingHorizontal: 18,
    paddingVertical: 10,
    backgroundColor: "#FFFFFF",
  },
  inputShell: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: "#F5F5F3",
    borderRadius: 999,
    paddingLeft: 16,
    paddingRight: 5,
    paddingVertical: 5,
  },
  textInput: {
    flex: 1,
    color: "#111111",
    fontSize: 12,
    paddingVertical: 6,
  },
  sendPill: {
    backgroundColor: "#111111",
    paddingHorizontal: 16,
    paddingVertical: 8,
    borderRadius: 999,
  },
  sendPillDisabled: {
    backgroundColor: "#DCDCD7",
  },
  sendPillText: {
    color: "#FFFFFF",
    fontSize: 12,
    fontWeight: "600",
  },
});
