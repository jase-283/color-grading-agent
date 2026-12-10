import React from "react";
import { Modal, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import type { CheckpointItem, ContextPruningMetrics, HarnessSSEEvent } from "../types";

interface Props {
  visible: boolean;
  onClose: () => void;
  events: HarnessSSEEvent[];
  pruningMetrics: ContextPruningMetrics | null;
  checkpoints: CheckpointItem[];
  activeVersion: number;
  onRollback: (cpId: string) => void;
}

function formatEventItem(ev: HarnessSSEEvent): { title: string; detail: string; emphasize?: boolean } {
  switch (ev.event) {
    case "session_started":
      return { title: "创建调色会话", detail: `ID · ${String(ev.data.session_id || "").slice(0, 8)}` };
    case "context_pruned":
      return {
        title: "多模态视觉窗口裁剪",
        detail: `保留 ${ev.data.active_images_count} 图 · 剥离旧渲染图 ${ev.data.pruned_images_count} 张 · 节省 ${Math.round((ev.data.saved_ratio || 0) * 100)}% Tokens`,
      };
    case "agent_thinking":
      return { title: `推理思考 · Step ${ev.step}`, detail: String(ev.data.thought || ""), emphasize: true };
    case "tool_called":
      return {
        title: `执行算子工具 · ${ev.data.tool_name}`,
        detail: JSON.stringify(ev.data.arguments || {}).slice(0, 130),
      };
    case "subagent_started":
      return {
        title: `独立质检子 Agent · ${ev.data.subagent}`,
        detail: String(ev.data.purpose || "空白上下文无偏审美复核"),
      };
    case "subagent_finished": {
      const v = ev.data.verdict || {};
      return {
        title: `质检结论 · ${v.verdict || "PASS"} (${v.score || 90})`,
        detail: v.comment || (v.issues || []).join("；") || "色彩与明暗层次协调",
        emphasize: true,
      };
    }
    case "memory_updated":
      return {
        title: "更新个人审美偏好画像",
        detail: (ev.data.learned_rules || []).join("；"),
      };
    case "checkpoint_saved":
      return {
        title: `保存版本快照 · v${ev.data.version_num}`,
        detail: "已完成原尺寸大图渲染与 33³ .cube LUT 烘焙",
        emphasize: true,
      };
    case "agent_completed":
      return { title: "本次闭环交付完成", detail: String(ev.data.final_reply || ""), emphasize: true };
    case "error":
      return { title: "运行提示", detail: String(ev.data.message || "") };
    default:
      return { title: ev.event, detail: JSON.stringify(ev.data).slice(0, 100) };
  }
}

export function AgentTraceModal({
  visible,
  onClose,
  events,
  pruningMetrics,
  checkpoints,
  activeVersion,
  onRollback,
}: Props) {
  return (
    <Modal visible={visible} animationType="slide" transparent onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <View style={styles.sheet}>
          <View style={styles.grabberWrap}>
            <View style={styles.grabber} />
          </View>

          <View style={styles.header}>
            <View>
              <Text style={styles.title}>运行轨迹与历史版本</Text>
              <Text style={styles.subtitle}>AGENT HARNESS · TIME-TRAVEL</Text>
            </View>
            <Pressable onPress={onClose} style={styles.closeBtn}>
              <Text style={styles.closeText}>完成</Text>
            </Pressable>
          </View>

          <ScrollView style={styles.body} contentContainerStyle={{ paddingBottom: 28 }}>
            {/* 多模态上下文裁剪统计 */}
            {pruningMetrics && (
              <View style={styles.statsCard}>
                <Text style={styles.groupTitle}>CONTEXT PRUNING · 多模态上下文裁剪</Text>
                <View style={styles.statsGrid}>
                  <View style={styles.statCell}>
                    <Text style={styles.statValue}>{pruningMetrics.active_images_count}</Text>
                    <Text style={styles.statLabel}>活跃挂载图</Text>
                  </View>
                  <View style={styles.statCell}>
                    <Text style={styles.statValue}>{pruningMetrics.pruned_images_count}</Text>
                    <Text style={styles.statLabel}>已剥离旧图</Text>
                  </View>
                  <View style={styles.statCell}>
                    <Text style={styles.statValue}>
                      {Math.round((pruningMetrics.saved_ratio || 0) * 100)}%
                    </Text>
                    <Text style={styles.statLabel}>
                      节省 ({pruningMetrics.saved_tokens} tok)
                    </Text>
                  </View>
                </View>
              </View>
            )}

            {/* 历史版本快照回退 */}
            {checkpoints.length > 0 && (
              <View style={styles.section}>
                <Text style={styles.groupTitle}>VERSIONS · 调色快照回退</Text>
                {checkpoints.map((cp) => {
                  const isCurrent = cp.version_num === activeVersion;
                  return (
                    <View key={cp.id} style={[styles.cpCard, isCurrent && styles.cpCardActive]}>
                      <View style={{ flex: 1 }}>
                        <Text style={styles.cpName}>
                          版本 v{cp.version_num} ·{" "}
                          {cp.trigger_type === "auto_grade"
                            ? "自动选风成片"
                            : cp.trigger_type === "rollback"
                            ? "历史回退"
                            : "对话精调"}
                        </Text>
                        {!!cp.user_instruction && (
                          <Text style={styles.cpNote}>“{cp.user_instruction}”</Text>
                        )}
                      </View>
                      {isCurrent ? (
                        <View style={styles.activePill}>
                          <Text style={styles.activePillText}>当前</Text>
                        </View>
                      ) : (
                        <Pressable onPress={() => onRollback(cp.id)} style={styles.restoreBtn}>
                          <Text style={styles.restoreBtnText}>回退</Text>
                        </Pressable>
                      )}
                    </View>
                  );
                })}
              </View>
            )}

            {/* 步骤时间线 */}
            <View style={styles.section}>
              <Text style={styles.groupTitle}>TIMELINE · 推理与工具流</Text>
              {events
                .filter((e) => e.event !== "tool_result")
                .map((ev, idx) => {
                  const item = formatEventItem(ev);
                  return (
                    <View key={idx} style={styles.timelineRow}>
                      <View
                        style={[
                          styles.timelineDot,
                          item.emphasize && styles.timelineDotDark,
                        ]}
                      />
                      <View style={styles.timelineContent}>
                        <Text
                          style={[
                            styles.timelineTitle,
                            item.emphasize && styles.timelineTitleDark,
                          ]}
                        >
                          {item.title}
                        </Text>
                        {!!item.detail && (
                          <Text style={styles.timelineDetail}>{item.detail}</Text>
                        )}
                      </View>
                    </View>
                  );
                })}
            </View>
          </ScrollView>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: "rgba(17, 17, 17, 0.28)",
    justifyContent: "flex-end",
  },
  sheet: {
    maxHeight: "84%",
    backgroundColor: "#FFFFFF",
    borderTopLeftRadius: 28,
    borderTopRightRadius: 28,
    paddingHorizontal: 20,
    paddingTop: 8,
  },
  grabberWrap: {
    alignItems: "center",
    paddingVertical: 6,
  },
  grabber: {
    width: 36,
    height: 4,
    borderRadius: 2,
    backgroundColor: "#E2E2DD",
  },
  header: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingBottom: 14,
    borderBottomWidth: 1,
    borderBottomColor: "#F0F0EC",
  },
  title: {
    color: "#111111",
    fontSize: 16,
    fontWeight: "600",
  },
  subtitle: {
    color: "#9A9A93",
    fontSize: 9,
    fontWeight: "600",
    letterSpacing: 1.2,
    marginTop: 2,
  },
  closeBtn: {
    backgroundColor: "#F5F5F3",
    paddingHorizontal: 13,
    paddingVertical: 6,
    borderRadius: 999,
  },
  closeText: {
    color: "#111111",
    fontSize: 12,
    fontWeight: "600",
  },
  body: {
    marginTop: 16,
  },
  groupTitle: {
    color: "#8E8E87",
    fontSize: 10,
    fontWeight: "600",
    letterSpacing: 1.0,
    marginBottom: 10,
  },
  statsCard: {
    backgroundColor: "#F7F7F5",
    borderRadius: 16,
    padding: 14,
    marginBottom: 18,
  },
  statsGrid: {
    flexDirection: "row",
    justifyContent: "space-between",
  },
  statCell: {
    flex: 1,
  },
  statValue: {
    color: "#111111",
    fontSize: 18,
    fontWeight: "600",
    letterSpacing: -0.3,
  },
  statLabel: {
    color: "#8A8A83",
    fontSize: 11,
    marginTop: 2,
  },
  section: {
    marginBottom: 20,
  },
  cpCard: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: "#FAFAFA",
    padding: 12,
    borderRadius: 14,
    marginBottom: 8,
    borderWidth: 1,
    borderColor: "#EFEFEA",
  },
  cpCardActive: {
    backgroundColor: "#F7F7F5",
    borderColor: "#111111",
  },
  cpName: {
    color: "#111111",
    fontSize: 13,
    fontWeight: "600",
  },
  cpNote: {
    color: "#71716A",
    fontSize: 11,
    marginTop: 3,
  },
  activePill: {
    backgroundColor: "#111111",
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 999,
  },
  activePillText: {
    color: "#FFFFFF",
    fontSize: 10,
    fontWeight: "600",
  },
  restoreBtn: {
    backgroundColor: "#FFFFFF",
    paddingHorizontal: 12,
    paddingVertical: 5,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: "#DCDCD6",
  },
  restoreBtnText: {
    color: "#111111",
    fontSize: 11,
    fontWeight: "600",
  },
  timelineRow: {
    flexDirection: "row",
    alignItems: "flex-start",
    marginBottom: 14,
  },
  timelineDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: "#CCCCC6",
    marginTop: 6,
    marginRight: 12,
  },
  timelineDotDark: {
    backgroundColor: "#111111",
  },
  timelineContent: {
    flex: 1,
  },
  timelineTitle: {
    color: "#6E6E68",
    fontSize: 12,
    fontWeight: "600",
  },
  timelineTitleDark: {
    color: "#111111",
  },
  timelineDetail: {
    color: "#71716B",
    fontSize: 12,
    lineHeight: 17,
    marginTop: 2,
  },
});
