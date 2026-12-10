import * as ImagePicker from "expo-image-picker";
import React, { useEffect, useState } from "react";
import {
  ActivityIndicator,
  Image,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import {
  fetchStyles,
  fetchUserMemories,
  ingestCustomStyleCard,
  resolveMediaUrl,
} from "../api";
import type { AestheticMemoryItem, StyleCard } from "../types";

interface Props {
  visible: boolean;
  onClose: () => void;
}

export function StyleLibraryModal({ visible, onClose }: Props) {
  const [stylesList, setStylesList] = useState<StyleCard[]>([]);
  const [memories, setMemories] = useState<AestheticMemoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [ingesting, setIngesting] = useState(false);
  const [customName, setCustomName] = useState("");
  const [statusMsg, setStatusMsg] = useState("");

  const loadData = async () => {
    setLoading(true);
    try {
      const [s, m] = await Promise.all([fetchStyles(), fetchUserMemories()]);
      setStylesList(s);
      setMemories(m);
    } catch (e: any) {
      setStatusMsg(e?.message || "加载失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (visible) {
      setStatusMsg("");
      loadData();
    }
  }, [visible]);

  const handleIngestPhoto = async () => {
    const res = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ["images"],
      quality: 0.92,
    });
    if (res.canceled || !res.assets?.length) return;

    const asset = res.assets[0];
    const title = customName.trim() || `收藏样片 #${stylesList.length + 1}`;
    setIngesting(true);
    setStatusMsg("正在解析样片色彩特征并生成基准参数...");
    try {
      await ingestCustomStyleCard(title, "相册收藏参考样片", {
        uri: asset.uri,
        fileName: asset.fileName || "reference_style.jpg",
        mimeType: asset.mimeType || "image/jpeg",
        file: (asset as any).file,
      });
      setCustomName("");
      setStatusMsg(`已将「${title}」加入风格知识库`);
      await loadData();
    } catch (e: any) {
      setStatusMsg(e?.message || "入库失败");
    } finally {
      setIngesting(false);
    }
  };

  return (
    <Modal visible={visible} animationType="slide" transparent onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <View style={styles.sheet}>
          <View style={styles.grabberWrap}>
            <View style={styles.grabber} />
          </View>

          <View style={styles.header}>
            <View>
              <Text style={styles.title}>样片风格库与审美偏好</Text>
              <Text style={styles.subtitle}>STYLE LIBRARY · AESTHETIC MEMORY</Text>
            </View>
            <Pressable onPress={onClose} style={styles.closeBtn}>
              <Text style={styles.closeText}>完成</Text>
            </Pressable>
          </View>

          <ScrollView style={styles.body} contentContainerStyle={{ paddingBottom: 32 }}>
            {/* 样片收藏入库 */}
            <View style={styles.ingestCard}>
              <Text style={styles.sectionCaption}>收藏新参考样片入库</Text>
              <View style={styles.ingestRow}>
                <TextInput
                  value={customName}
                  onChangeText={setCustomName}
                  placeholder="输入风格名称，如：镰仓海边胶片"
                  placeholderTextColor="#A1A19A"
                  style={styles.input}
                />
                <Pressable
                  onPress={handleIngestPhoto}
                  disabled={ingesting}
                  style={[styles.ingestBtn, ingesting && { opacity: 0.5 }]}
                >
                  <Text style={styles.ingestBtnText}>{ingesting ? "解析中" : "+ 导入样片"}</Text>
                </Pressable>
              </View>
              {!!statusMsg && <Text style={styles.statusHint}>{statusMsg}</Text>}
            </View>

            {/* 个人审美记忆 */}
            <View style={styles.memorySection}>
              <Text style={styles.groupLabel}>AESTHETIC MEMORY · 个人偏好 ({memories.length})</Text>
              {memories.length === 0 ? (
                <Text style={styles.emptyHint}>
                  在对话微调中表达你的喜好（如“喜欢清透冷白皮”），系统会自动在此沉淀你的审美画像。
                </Text>
              ) : (
                <View style={styles.memoryList}>
                  {memories.map((m) => (
                    <View key={m.id} style={styles.memoryItem}>
                      <Text style={styles.memoryText}>{m.rule_summary}</Text>
                      <Text style={styles.memoryWeight}>×{m.confidence}</Text>
                    </View>
                  ))}
                </View>
              )}
            </View>

            {/* 样片集合 */}
            <Text style={styles.groupLabel}>CURATED STYLES · 风格样片 ({stylesList.length})</Text>
            {loading ? (
              <ActivityIndicator color="#111111" style={{ marginVertical: 24 }} />
            ) : (
              stylesList.map((card) => {
                const imgUrl = resolveMediaUrl(card.sample_image_url);
                return (
                  <View key={card.id} style={styles.styleCard}>
                    {imgUrl && <Image source={{ uri: imgUrl }} style={styles.thumb} />}
                    <View style={styles.cardBody}>
                      <View style={styles.cardHeaderRow}>
                        <Text style={styles.cardTitle}>{card.name}</Text>
                        <Text style={styles.cardKind}>
                          {card.is_builtin ? "CURATED" : "CUSTOM"}
                        </Text>
                      </View>
                      <Text style={styles.cardDesc} numberOfLines={2}>
                        {card.description}
                      </Text>
                      <Text style={styles.cardTags} numberOfLines={1}>
                        {[...(card.scene_tags || []), ...(card.lighting_tags || [])]
                          .slice(0, 4)
                          .join(" · ")}
                      </Text>
                    </View>
                  </View>
                );
              })
            )}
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
    maxHeight: "86%",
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
  ingestCard: {
    backgroundColor: "#F7F7F5",
    padding: 14,
    borderRadius: 16,
    marginBottom: 20,
  },
  sectionCaption: {
    color: "#111111",
    fontSize: 13,
    fontWeight: "600",
    marginBottom: 10,
  },
  ingestRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  input: {
    flex: 1,
    backgroundColor: "#FFFFFF",
    color: "#111111",
    fontSize: 12,
    paddingHorizontal: 12,
    paddingVertical: 9,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: "#E6E6E1",
  },
  ingestBtn: {
    backgroundColor: "#111111",
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 10,
  },
  ingestBtnText: {
    color: "#FFFFFF",
    fontSize: 12,
    fontWeight: "600",
  },
  statusHint: {
    color: "#575752",
    fontSize: 11,
    marginTop: 8,
  },
  groupLabel: {
    color: "#8E8E87",
    fontSize: 10,
    fontWeight: "600",
    letterSpacing: 1.0,
    marginBottom: 10,
  },
  memorySection: {
    marginBottom: 22,
  },
  emptyHint: {
    color: "#9A9A93",
    fontSize: 12,
    lineHeight: 18,
  },
  memoryList: {
    gap: 6,
  },
  memoryItem: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    backgroundColor: "#F7F7F5",
    paddingHorizontal: 12,
    paddingVertical: 9,
    borderRadius: 10,
  },
  memoryText: {
    color: "#111111",
    fontSize: 12,
    fontWeight: "500",
    flex: 1,
  },
  memoryWeight: {
    color: "#8E8E87",
    fontSize: 11,
    fontWeight: "600",
    marginLeft: 8,
  },
  styleCard: {
    flexDirection: "row",
    backgroundColor: "#FFFFFF",
    borderRadius: 16,
    overflow: "hidden",
    marginBottom: 10,
    borderWidth: 1,
    borderColor: "#EFEFEA",
  },
  thumb: {
    width: 84,
    height: 84,
    backgroundColor: "#F5F5F3",
  },
  cardBody: {
    flex: 1,
    padding: 11,
    justifyContent: "space-between",
  },
  cardHeaderRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  cardTitle: {
    color: "#111111",
    fontSize: 13,
    fontWeight: "600",
    flex: 1,
  },
  cardKind: {
    color: "#9A9A93",
    fontSize: 9,
    fontWeight: "600",
    letterSpacing: 0.8,
    marginLeft: 6,
  },
  cardDesc: {
    color: "#6E6E68",
    fontSize: 11,
    lineHeight: 15,
    marginTop: 2,
  },
  cardTags: {
    color: "#A1A19A",
    fontSize: 10,
    marginTop: 4,
  },
});
