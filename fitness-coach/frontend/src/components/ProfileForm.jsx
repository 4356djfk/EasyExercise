import { useState } from 'react';
import styles from './ProfileForm.module.css';

const GOALS = [
  { value: 'general fitness', label: '综合体能' },
  { value: 'build muscle', label: '增肌' },
  { value: 'lose weight', label: '减脂' },
  { value: 'rehabilitation', label: '康复' },
  { value: 'endurance', label: '耐力' },
];
const LEVELS = [
  { value: 'beginner', label: '新手' },
  { value: 'intermediate', label: '中级' },
  { value: 'advanced', label: '高级' },
];
const INJURIES = [
  { value: 'lower_back', label: '下背' },
  { value: 'knee', label: '膝盖' },
  { value: 'shoulder', label: '肩膀' },
  { value: 'neck', label: '颈椎' },
  { value: 'wrist', label: '手腕' },
  { value: 'ankle', label: '脚踝' },
  { value: 'hip', label: '髋部' },
  { value: 'elbow', label: '手肘' },
];
const EQUIPMENT = [
  { value: 'body only', label: '徒手' },
  { value: 'dumbbell', label: '哑铃' },
  { value: 'barbell', label: '杠铃' },
  { value: 'bands', label: '弹力带' },
  { value: 'kettlebells', label: '壶铃' },
  { value: 'machine', label: '器械' },
  { value: 'cable', label: '龙门架' },
];

export default function ProfileForm({ onSubmit }) {
  const [form, setForm] = useState({
    age: 30, weight: 75, height: 175,
    injury_history: [], goal: 'general fitness',
    equipment: ['body only'], experience_level: 'beginner',
  });
  const [errors, setErrors] = useState({});

  const set = (key, val) => setForm(f => ({ ...f, [key]: val }));

  const toggleArray = (arr, item) =>
    arr.includes(item) ? arr.filter(i => i !== item) : [...arr, item];

  const validate = () => {
    const e = {};
    if (form.age < 10 || form.age > 100) e.age = '年龄需在10-100之间';
    if (form.weight < 30 || form.weight > 300) e.weight = '体重需在30-300 kg之间';
    if (form.height < 100 || form.height > 250) e.height = '身高需在100-250 cm之间';
    setErrors(e);
    return Object.keys(e).length === 0;
  };

  const handleSubmit = () => {
    if (validate()) {
      onSubmit(form, { duration_weeks: 4, sessions_per_week: 3 });
    }
  };

  return (
    <div className={styles.card}>
      <div className={styles.row}>
        <div className={styles.inlineField}>
          <label>年龄</label>
          <input type="number" value={form.age}
            onChange={e => set('age', Number(e.target.value))} />
          {errors.age && <span className={styles.err}>{errors.age}</span>}
        </div>
        <div className={styles.inlineField}>
          <label>体重(kg)</label>
          <input type="number" value={form.weight}
            onChange={e => set('weight', Number(e.target.value))} />
          {errors.weight && <span className={styles.err}>{errors.weight}</span>}
        </div>
        <div className={styles.inlineField}>
          <label>身高(cm)</label>
          <input type="number" value={form.height}
            onChange={e => set('height', Number(e.target.value))} />
          {errors.height && <span className={styles.err}>{errors.height}</span>}
        </div>
        <div className={styles.inlineField}>
          <label>目标</label>
          <select value={form.goal} onChange={e => set('goal', e.target.value)}>
            {GOALS.map(g => <option key={g.value} value={g.value}>{g.label}</option>)}
          </select>
        </div>
        <div className={styles.inlineField}>
          <label>经验</label>
          <select value={form.experience_level} onChange={e => set('experience_level', e.target.value)}>
            {LEVELS.map(l => <option key={l.value} value={l.value}>{l.label}</option>)}
          </select>
        </div>
      </div>

      <div className={styles.row}>
        <div className={styles.chipGroup}>
          <span className={styles.chipLabel}>伤病史</span>
          {INJURIES.map(i => (
            <button key={i.value} type="button"
              className={`${styles.chip} ${form.injury_history.includes(i.value) ? styles.chipActiveInjury : ''}`}
              onClick={() => set('injury_history', toggleArray([...form.injury_history], i.value))}>
              {i.label}
            </button>
          ))}
        </div>
      </div>

      <div className={styles.row}>
        <div className={styles.chipGroup}>
          <span className={styles.chipLabel}>器械</span>
          {EQUIPMENT.map(eq => (
            <button key={eq.value} type="button"
              className={`${styles.chip} ${form.equipment.includes(eq.value) ? styles.chipActive : ''}`}
              onClick={() => set('equipment', toggleArray([...form.equipment], eq.value))}>
              {eq.label}
            </button>
          ))}
        </div>
        <button className={styles.submit} onClick={handleSubmit}>
          生成训练计划
        </button>
      </div>
    </div>
  );
}
