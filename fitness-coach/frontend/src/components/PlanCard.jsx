import { useState } from 'react';
import ExerciseItem from './ExerciseItem';
import RiskBadge from './RiskBadge';
import styles from './PlanCard.module.css';

export default function PlanCard({ data }) {
  const { sessions = [], overallRisk, replacedCount, totalExercises } = data;
  const [collapsed, setCollapsed] = useState(false);

  return (
    <div className={styles.card}>
      <div
        className={`${styles.header} ${styles.clickable}`}
        onClick={() => setCollapsed((v) => !v)}
      >
        <span className={styles.title}>
          <span className={`${styles.toggleArrow} ${collapsed ? '' : styles.arrowOpen}`}>▼</span>
          训练计划
        </span>
        <div className={styles.headerBadges}>
          <span className={styles.session}>共 {totalExercises || 0} 个动作</span>
          <RiskBadge level={overallRisk} />
        </div>
      </div>

      <div className={`${styles.collapsible} ${collapsed ? '' : styles.collapsibleOpen}`}>
        {replacedCount > 0 && (
          <div className={styles.replacedNotice}>
            已替换 {replacedCount} 个高风险动作
          </div>
        )}

        {sessions.map((session) => (
          <div key={session.session} className={styles.sessionSection}>
            <div className={styles.sessionHeader}>
              <span className={styles.sessionNumber}>第{session.session}天</span>
              {session.focus && <span className={styles.sessionFocus}>{session.focus}</span>}
              <span className={styles.sessionCount}>{session.exercises.length} 个动作</span>
            </div>
            <div className={styles.exerciseList}>
              {session.exercises.map((ex, i) => (
                <ExerciseItem key={`${session.session}-${i}`} exercise={ex} />
              ))}
            </div>
          </div>
        ))}

        <div className={styles.footer}>
          共{sessions.length}个训练日 · 整体风险: {overallRisk === 'safe' ? '安全' : overallRisk === 'caution' ? '需注意' : '高风险'}
        </div>
      </div>
    </div>
  );
}
